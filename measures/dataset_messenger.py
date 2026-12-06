#!/usr/bin/env python3
"""Dataset transport for six NearS realtime ciphers through Discord / Telemost.

TCP coordinates files only. Encrypted audio passes exclusively through the
selected messenger's microphone/speaker, not TCP. Encryption is prepared before
playback; the 20-ms encrypted frames are then played at real-time speed.

Run from the project root: python3 -m measures.dataset_messenger ...
"""

import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS',
           'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('MALLOC_ARENA_MAX', '2')
os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
os.environ.setdefault('MPLBACKEND', 'Agg')

import argparse
import csv
import importlib
import json
import math
import re
import shutil
import socket
import subprocess as sp
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.sync import Synchronizer, getGuards
from app.realtime import VirtualDevice, TX_SINK, RX_SINK, floatToInts, intToFloats, load_source

FS = 16000
RATE = 20000
CORE = 320
GUARD = 80
FRAME = CORE + GUARD
CYCLE = 64
PORT = 49777

ALGOS = {
    '1': ('algoss.alg1_sim.adapter', 'alg1_sim'),
    '2': ('algoss.alg2_wavelet.adapter', 'alg2_wavelet'),
    '3': ('algoss.alg3_lossless.adapter', 'alg3_lossless'),
    '5': ('algoss.alg5_emd.adapter', 'alg5_emd'),
    '6': ('algoss.alg6_wht.adapter', 'alg6_wht'),
    '7': ('algoss.alg7_kra.adapter', 'alg7_kra'),
}


def note(*values):
    print(*values, flush=True)


def send(sock, obj):
    sock.sendall((json.dumps(obj, ensure_ascii=False) + '\n').encode('utf-8'))


def recv(stream, expected=None):
    row = stream.readline()
    if not row:
        raise ConnectionError('TCP: remote side closed the connection')
    msg = json.loads(row)
    if msg.get('type') == 'ERROR':
        raise RuntimeError(msg.get('reason', 'Remote error'))
    if expected is not None and msg.get('type') != expected:
        raise RuntimeError(f'TCP: expected {expected}, received {msg}')
    return msg


def wav_writer(path, rate):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = wave.open(str(path), 'wb')
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(rate)
    return w


def wav_header(path):
    with wave.open(str(path), 'rb') as w:
        return w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()


def samples_to_bytes(samples):
    return floatToInts(samples).tobytes()


def bytes_to_samples(data):
    return intToFloats(np.frombuffer(data, dtype='<i2'))


def select_files(folder, start, end, n_files):
    paths = [p for p in Path(folder).glob('*.wav') if p.is_file()]
    if not paths:
        raise FileNotFoundError(f'No WAV files in {folder}')

    def number(path):
        match = re.search(r'(\d+)$', path.stem)
        return int(match.group(1)) if match else None

    paths.sort(key=lambda p: (number(p) is None, number(p) or 0, p.name))
    if start is not None:
        paths = [p for p in paths if number(p) is not None and number(p) >= start]
    if end is not None:
        paths = [p for p in paths if number(p) is not None and number(p) <= end]
    if n_files is not None:
        paths = paths[:n_files]
    if not paths:
        raise ValueError('File selection is empty')
    return paths


def prepare_input(src, target, preroll, tail):
    """Convert to 16 kHz PCM16 mono; pad entire session to ALG7's batch of 4."""
    src, target = Path(src), Path(target)
    converted = target.with_name('converted16k.wav')
    cmd = ['ffmpeg', '-nostdin', '-y', '-hide_banner', '-loglevel', 'error',
           '-i', str(src), '-map', '0:a:0', '-vn', '-ac', '1', '-ar', str(FS),
           '-c:a', 'pcm_s16le', str(converted)]
    sp.run(cmd, check=True)
    with wave.open(str(converted), 'rb') as original:
        if (original.getnchannels(), original.getsampwidth(), original.getframerate()) != (1, 2, FS):
            raise ValueError('ffmpeg failed to produce PCM16 mono 16kHz')
        samples = original.getnframes()
        if not samples:
            raise ValueError('Empty audio file')
        useful_frames = math.ceil(samples / CORE)
        end_pad = useful_frames * CORE - samples
        extra_tail = (-(preroll + useful_frames + tail)) % 4
        tail += extra_tail
        with wav_writer(target, FS) as output:
            output.writeframes(b'\0' * (preroll * CORE * 2))
            while True:
                part = original.readframes(65536)
                if not part:
                    break
                output.writeframes(part)
            output.writeframes(b'\0' * ((end_pad + tail * CORE) * 2))
    converted.unlink(missing_ok=True)
    return {'samples': samples, 'content_frames': useful_frames,
            'start_frame': preroll, 'total_frames': preroll + useful_frames + tail,
            'source_name': src.name}


def make_cipher(alg, secret):
    """Use exactly the existing realtime adapter; do not reimplement ciphers."""
    if alg == '6':
        # ALG6 sets META_SECRET in a cached source-module namespace at init.
        # A fresh namespace is mandatory when creating a different-key instance.
        load_source.cache_clear()
    cls = importlib.import_module(ALGOS[alg][0]).Cipher
    return cls(int(secret))


def encode_wire(prepared, destination, alg, secret, payload_gain, guard_amp):
    cipher = make_cipher(alg, secret)
    guards = np.asarray(getGuards(), dtype=np.float32)
    batch = int(getattr(cipher, 'encode_batch_size', 1))
    total = 0
    try:
        with wave.open(str(prepared), 'rb') as source, wav_writer(destination, RATE) as result:
            if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, FS):
                raise ValueError('Prepared input must be PCM16 mono 16kHz')
            if source.getnframes() % (CORE * batch):
                raise ValueError(f'Input must have whole {batch}-frame batches')
            while True:
                raw = source.readframes(CORE * batch)
                if not raw:
                    break
                frames = bytes_to_samples(raw).reshape(batch, CORE)
                indexes = np.arange(total, total + batch, dtype=np.int64)
                if batch > 1:
                    out = cipher.encode_batch(frames, indexes)
                else:
                    out = np.asarray([cipher.encode(frames[0], total)])
                out = np.asarray(out, dtype=np.float32)
                if out.shape != (batch, CORE) or not np.isfinite(out).all():
                    raise RuntimeError(f'ALG{alg} produced invalid shape/NaN at frame {total}: {out.shape}')
                for j, index in enumerate(indexes):
                    packet = np.concatenate((out[j] * payload_gain,
                                             guards[int(index) % CYCLE] * guard_amp))
                    result.writeframes(samples_to_bytes(packet))
                total += batch
    finally:
        cipher.close()
    return total


def create_sync64(path, guard_amp):
    guards = np.asarray(getGuards(), dtype=np.float32)
    with wav_writer(path, RATE) as w:
        for idx in range(CYCLE):
            packet = np.concatenate((np.zeros(CORE, np.float32), guards[idx] * guard_amp))
            w.writeframes(samples_to_bytes(packet))


def open_player():
    return sp.Popen(['pacat', '--playback', '--raw', f'--device={TX_SINK}',
                     f'--rate={RATE}', '--channels=1', '--format=s16le',
                     '--latency-msec=30'], stdin=sp.PIPE, bufsize=0)


def play_wire(path, player):
    if wav_header(path)[:3] != (1, 2, RATE):
        raise ValueError('Wire WAV must be PCM16 mono 20000Hz')
    with wave.open(str(path), 'rb') as w:
        start = time.monotonic()
        i = 0
        while True:
            block = w.readframes(FRAME)
            if not block:
                break
            player.stdin.write(block)
            i += 1
            delay = start + i * .020 - time.monotonic()
            if delay > 0:
                time.sleep(delay)
    if player.poll() is not None:
        raise RuntimeError(f'Audio player terminated: {player.returncode}')


def sync_warmup_loop(path, player, halt, errors):
    try:
        with wave.open(str(path), 'rb') as w:
            data = w.readframes(w.getnframes())
        if len(data) != CYCLE * FRAME * 2:
            raise ValueError('sync64 WAV must contain exactly 64 frames')
        parts = [data[i * FRAME * 2:(i+1) * FRAME * 2] for i in range(CYCLE)]
        start = time.monotonic()
        idx = 0
        while not halt.is_set():
            player.stdin.write(parts[idx % CYCLE])
            idx += 1
            remaining = start + idx * .020 - time.monotonic()
            if remaining > 0:
                halt.wait(remaining)
    except Exception as exc:
        errors.append(exc)
        halt.set()


def start_live_capture():
    proc = sp.Popen(['parec', '--raw', f'--device={RX_SINK}.monitor',
                     f'--rate={RATE}', '--channels=1', '--format=s16le',
                     '--latency-msec=30'], stdout=sp.PIPE, bufsize=0)
    return proc


def detect_sync(timeout):
    """Listen for the exact project's guard acquisition, without decoding audio."""
    locked = threading.Event()
    stopped = threading.Event()
    errors = []
    sync = Synchronizer(None, lambda event: locked.set() if event.get('event') == 'acquired' else None)
    proc = start_live_capture()

    def reader():
        try:
            while not stopped.is_set():
                raw = proc.stdout.read(4096)
                if not raw:
                    break
                raw = raw[:len(raw) - (len(raw) % 2)]
                if raw and not locked.is_set():
                    sync.push(bytes_to_samples(raw), time.monotonic())
        except Exception as e:
            errors.append(e)
            stopped.set()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout
    while not locked.is_set() and not errors and proc.poll() is None:
        if time.monotonic() >= deadline:
            break
        locked.wait(.2)
    stopped.set()
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except sp.TimeoutExpired:
        proc.kill(); proc.wait()
    thread.join(timeout=3)
    if thread.is_alive():
        raise RuntimeError('PN detector thread did not terminate')
    if errors:
        raise RuntimeError(f'PN detector failed: {errors[0]}')
    if not locked.is_set():
        raise TimeoutError('No PN synchronization through messenger within timeout')


def capture_start(raw_path):
    f = open(raw_path, 'wb')
    proc = start_live_capture()
    errors = []

    def drain():
        try:
            while True:
                chunk = proc.stdout.read(8192)
                if not chunk:
                    break
                f.write(chunk)
        except Exception as exc:
            errors.append(exc)
        finally:
            f.close()

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    time.sleep(.25)
    if proc.poll() is not None:
        raise RuntimeError('parec terminated; check the messenger output is routed to NearS_RX')
    return proc, reader, errors


def capture_stop(proc, reader, errors, raw_path, wav_path):
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except sp.TimeoutExpired:
        proc.kill(); proc.wait()
    reader.join(timeout=3)
    if reader.is_alive():
        raise RuntimeError('Audio capture thread did not terminate')
    if errors:
        raise RuntimeError(f'Audio capture failed: {errors[0]}')
    with wav_writer(wav_path, RATE) as w, open(raw_path, 'rb') as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            w.writeframes(chunk)
    raw_path.unlink(missing_ok=True)
    if wav_header(wav_path)[3] < FRAME:
        raise RuntimeError('Messenger returned less than one audio frame')


def find_first_audio(path):
    """Approximate transport start from recorded silence followed by first guard."""
    with wave.open(str(path), 'rb') as w:
        data = w.readframes(min(w.getnframes(), RATE * 12))
    x = bytes_to_samples(data)
    if len(x) < FRAME:
        return None
    usable = x[:len(x) // FRAME * FRAME].reshape(-1, FRAME)
    rms = np.sqrt(np.mean(usable.astype(np.float64) ** 2, axis=1))
    if not len(rms) or float(rms.max()) < .0025:
        return None
    threshold = max(.0025, float(np.percentile(rms, 90)) * .08)
    hits = np.where(rms > threshold)[0]
    return int(hits[0]) * FRAME if len(hits) else None


def decode_recording(wire_path, folder, alg, secret, wrong_secret, payload_gain,
                     guard_amp, pn_gain_correction):
    """One synchronizer pass, then independent correct-key and wrong-key passes.

    Keeping the two cipher instances separate also prevents ALG6's META_SECRET
    source-module global from being overwritten by the wrong-key instance.
    """
    folder = Path(folder)
    guards = np.asarray(getGuards(), dtype=np.float32) if pn_gain_correction else None
    rows = []
    events = []
    pn_gain = [1.0]
    with wav_writer(folder / 'rx_cipher.wav', FS) as raw_cipher:
        def on_frame(index, payload, status, meta):
            idx = int(index)
            valid = status == 'ok'
            if valid and guards is not None and meta.get('guard_pos') is not None:
                pos = int(meta['guard_pos'])
                observed = sync.buffer.part(pos, pos + GUARD)
                if observed is not None:
                    reference = guards[idx % CYCLE] * guard_amp
                    gain = float(np.dot(observed, reference) / max(np.dot(reference, reference), 1e-10))
                    if (float(meta.get('corr') or 0) >= .45) and (.25 <= gain <= 4):
                        pn_gain[0] = .85 * pn_gain[0] + .15 * gain
            core = np.asarray(payload, np.float32)[:CORE]
            core = np.clip(core / (payload_gain * (pn_gain[0] if pn_gain_correction else 1)), -1, 1) if valid else np.zeros(CORE, np.float32)
            raw_cipher.writeframes(samples_to_bytes(core))
            rows.append({'frame': idx, 'status': status, 'corr': meta.get('corr', ''),
                         'guard_pos': meta.get('guard_pos', ''), 'pn_gain': pn_gain[0]})

        def on_event(event):
            events.append(event)

        sync = Synchronizer(on_frame, on_event)
        with wave.open(str(wire_path), 'rb') as source:
            if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, RATE):
                raise ValueError('RX wire file is not PCM16 mono 20kHz')
            while True:
                block = source.readframes(4096)
                if not block:
                    break
                sync.push(bytes_to_samples(block))
        sync.finish()

    if not rows:
        raise RuntimeError('Synchronizer emitted no frames')
    acquired = next((e for e in events if e.get('event') == 'acquired'), None)
    if acquired is None:
        raise RuntimeError('Synchronizer did not acquire PN in recorded messenger audio')

    # PN phase cycles every 64 frames; estimate the number of completed cycles
    # from the leading silence in this *per-file* recording.
    first_audio = find_first_audio(wire_path)
    correction = 0
    if first_audio is not None:
        numerator = int(acquired['guard_pos']) - first_audio - CORE - int(acquired['frame']) * FRAME
        correction = max(0, round(numerator / (CYCLE * FRAME))) * CYCLE
    for row in rows:
        row['frame'] += correction
    with (folder / 'frames.csv').open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=['frame', 'status', 'corr', 'guard_pos', 'pn_gain'])
        writer.writeheader()
        writer.writerows(rows)
    (folder / 'events.jsonl').write_text(''.join(json.dumps(e, default=str) + '\n' for e in events), encoding='utf-8')

    def decode_branch(branch, key):
        cipher = make_cipher(alg, key)
        errors = 0
        try:
            with wave.open(str(folder / 'rx_cipher.wav'), 'rb') as cipher_wav, wav_writer(folder / f'rx_{branch}.wav', FS) as output:
                for row in rows:
                    raw = cipher_wav.readframes(CORE)
                    if len(raw) != CORE * 2:
                        raise ValueError('Cipher WAV does not match synchronizer rows')
                    idx, valid = row['frame'], row['status'] == 'ok'
                    if not valid:
                        if hasattr(cipher, 'decode_lost'):
                            try:
                                cipher.decode_lost(idx)
                            except Exception:
                                errors += 1
                        output.writeframes(b'\0' * (CORE * 2))
                        continue
                    wire = bytes_to_samples(raw)
                    try:
                        if hasattr(cipher, 'decode_frame'):
                            decoded = cipher.decode_frame(wire, idx)
                        else:
                            decoded = cipher.decode(wire, idx)
                        decoded = np.asarray(decoded, np.float32)
                        if decoded.shape != (CORE,) or not np.isfinite(decoded).all():
                            raise ValueError(f'Bad decoded array: {decoded.shape}')
                        output.writeframes(samples_to_bytes(decoded))
                    except Exception as exc:
                        errors += 1
                        if errors <= 5:
                            note(f'[RX ALG{alg} {branch}] bad frame={idx}: {exc!r}')
                        output.writeframes(b'\0' * (CORE * 2))
        finally:
            cipher.close()
        return errors

    correct_errors = decode_branch('correct', secret)
    wrong_errors = decode_branch('wrong', wrong_secret)
    return {'acquisitions': sync.stats.get('acquisitions', 0), 'reacquisitions': sync.stats.get('reacquisitions', 0),
            'frames_ok': sync.stats.get('frames_ok', 0), 'frames_lost': sync.stats.get('frames_lost', 0),
            'first_activity_sample': first_audio, 'index_cycle_correction': correction,
            'correct_decode_errors': correct_errors, 'wrong_decode_errors': wrong_errors,
            'emitted_frames': len(rows), 'rx_first_frame': min(r['frame'] for r in rows),
            'rx_last_frame': max(r['frame'] for r in rows)}


def dataset_dirs(root, service, alg):
    root = Path(root) / 'datasets' / service / ALGOS[alg][1]
    paths = {
        'cipher': root / f'encrypted_after_{service}',
        'correct': root / 'decrypted_correct',
        'wrong': root / 'decrypted_wrong',
        'metadata': root / 'metadata',
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def crop_and_save(folder, dirs, file_id, info, stats):
    """Place 320-sample blocks by PN frame index; never waveform-align ciphertext."""
    rows = list(csv.DictReader((folder / 'frames.csv').open(newline='', encoding='utf-8')))
    index_map = {}
    duplicates = 0
    for pos, row in enumerate(rows):
        i = int(row['frame'])
        old = index_map.get(i)
        if old is not None:
            duplicates += 1
        if old is None or (rows[old]['status'] != 'ok' and row['status'] == 'ok'):
            index_map[i] = pos

    start = int(info['start_frame'])
    end = start + int(info['content_frames'])
    sample_count = int(info['samples'])
    missing = sum(i not in index_map for i in range(start, end))
    lost = sum(i in index_map and rows[index_map[i]]['status'] != 'ok' for i in range(start, end))
    expected = end - start
    coverage = (expected - missing - lost) / max(1, expected)
    stats.update({'start_frame': start, 'content_frames': expected, 'expected_samples': sample_count,
                  'coverage': coverage, 'missing_frames': missing, 'lost_frames': lost,
                  'duplicate_frames': duplicates})
    for branch in ('cipher', 'correct', 'wrong'):
        with wave.open(str(folder / f'rx_{branch}.wav'), 'rb') as source, wav_writer(dirs[branch] / f'{file_id}.wav', FS) as dest:
            if source.getnframes() != len(rows) * CORE:
                raise ValueError(f'{branch}: synchronizer rows and audio disagree')
            # Read branch file once; each chunk corresponds exactly to one CSV row.
            blocks = [source.readframes(CORE) for _ in rows]
            for i in range(start, end):
                pos = index_map.get(i)
                if pos is None or rows[pos]['status'] != 'ok':
                    output = b'\0' * (CORE * 2)
                else:
                    output = blocks[pos]
                if i == end - 1:
                    output = output[:(sample_count - (expected - 1) * CORE) * 2]
                dest.writeframes(output)
    (dirs['metadata'] / f'{file_id}.json').write_text(json.dumps({**info, **stats}, indent=2, ensure_ascii=False), encoding='utf-8')
    return coverage


def clip_file_id(file_name, alg):
    stem = Path(file_name).stem
    stem = re.sub(r'[^a-zA-Z0-9_\-.]', '_', stem)
    return stem[:100] or f'alg{alg}'


def tx(args):
    files = select_files(args.dataset, args.start, args.end, args.n_files)
    note(f'TX: {len(files)} WAV files, algs={args.alg}, service={args.service}')
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.bind, args.port))
    server.listen(1)
    try:
        with VirtualDevice('tx'):
            note('In Discord / Telemost select microphone: NearS_TX_Microphone')
            note(f'TCP control: listening on {args.bind}:{args.port}')
            if sys.stdin.isatty():
                input('TX: Configure the messenger microphone, then ENTER > ')
            conn, peer = server.accept()
            note('TCP connected:', peer)
            with conn, conn.makefile('r', encoding='utf-8') as inp:
                hello = recv(inp, 'HELLO')
                if hello.get('algs') != args.alg or hello.get('rate') != RATE or hello.get('service') != args.service:
                    send(conn, {'type': 'ERROR', 'reason': 'Algorithms/service/rate mismatch'})
                    raise ValueError('TX and RX algorithm/service/rate parameters differ')
                send(conn, {'type': 'HELLO_OK', 'count': len(files) * len(args.alg)})
                with tempfile.TemporaryDirectory(prefix='nears_tx_sync_') as sync_tmp:
                    sync64 = Path(sync_tmp) / 'sync64.wav'
                    create_sync64(sync64, args.guard_amp)
                    finished = 0
                    for alg in args.alg:
                        for source in files:
                            name = clip_file_id(source.name, alg)
                            with tempfile.TemporaryDirectory(prefix=f'nears_tx_alg{alg}_') as tmp:
                                folder = Path(tmp)
                                info = prepare_input(source, folder / 'prepared.wav', args.preroll_frames, args.tail_frames)
                                info.update({'type': 'FILE', 'alg': alg, 'id': name})
                                note(f'[TX {finished+1}/{len(files)*len(args.alg)}] ALG{alg}: preparing {source.name}')
                                total = encode_wire(folder / 'prepared.wav', folder / 'tx_wire.wav', alg,
                                                    args.secret, args.payload_gain, args.guard_amp)
                                if total != info['total_frames']:
                                    raise ValueError('Encoder returned wrong frame count')
                                send(conn, info)
                                ready = recv(inp, 'SYNC_LISTENING')
                                if ready.get('id') != name or ready.get('alg') != alg:
                                    raise RuntimeError('Unexpected SYNC_LISTENING reply')
                                player = open_player()
                                halt = threading.Event()
                                errors = []
                                t = threading.Thread(target=sync_warmup_loop,
                                                     args=(sync64, player, halt, errors), daemon=True)
                                t.start()
                                try:
                                    response = recv(inp, 'SYNC_READY')
                                    if response.get('id') != name or response.get('alg') != alg:
                                        raise RuntimeError('Unexpected SYNC_READY reply')
                                    halt.set(); t.join(timeout=5)
                                    if t.is_alive() or errors:
                                        raise RuntimeError(f'PN loop failed: {errors}')
                                    # Let the messenger flush buffered warmup PN before
                                    # RX starts the file-only recording. Keep the
                                    # PulseAudio player/device alive between phases.
                                    time.sleep(args.warmup_drain)
                                    send(conn, {'type': 'WARMUP_STOPPED', 'id': name, 'alg': alg})
                                    ready = recv(inp, 'READY')
                                    if ready.get('id') != name or ready.get('alg') != alg:
                                        raise RuntimeError('Unexpected READY reply')
                                    note(f'[TX ALG{alg}] Playing {name} via {args.service} ({total/50:.1f} sec)')
                                    play_wire(folder / 'tx_wire.wav', player)
                                    send(conn, {'type': 'END', 'id': name, 'alg': alg})
                                    response = recv(inp, 'DONE')
                                    if response.get('id') != name or response.get('alg') != alg:
                                        raise RuntimeError('Unexpected DONE reply')
                                finally:
                                    halt.set(); t.join(timeout=3)
                                    try:
                                        if player.stdin and not player.stdin.closed:
                                            player.stdin.close()
                                        player.wait(timeout=4)
                                    except sp.TimeoutExpired:
                                        player.kill(); player.wait()
                                finished += 1
                                note(f'[TX] Done {finished}/{len(files)*len(args.alg)}: ALG{alg} {name}')
                    send(conn, {'type': 'FINISH'})
                    note('TX dataset finished')
    finally:
        server.close()


def rx(args):
    with VirtualDevice('rx'):
        note('In Discord / Telemost select speakers/output: NearS_RX (rx_sink)')
        if sys.stdin.isatty():
            input('RX: Configure messenger output, then ENTER > ')
        with socket.create_connection((args.host, args.port), timeout=30) as conn, conn.makefile('r', encoding='utf-8') as inp:
            conn.settimeout(None)
            send(conn, {'type': 'HELLO', 'algs': args.alg, 'rate': RATE, 'service': args.service})
            hello = recv(inp, 'HELLO_OK')
            note('RX connected. Expected files:', hello['count'])
            done = 0
            while True:
                message = recv(inp)
                if message['type'] == 'FINISH':
                    break
                if message['type'] != 'FILE':
                    raise RuntimeError(f'Unexpected message: {message}')
                alg, name = message['alg'], message['id']
                if alg not in args.alg:
                    raise ValueError(f'Unexpected ALG{alg}')
                dirs = dataset_dirs(args.out, args.service, alg)
                with tempfile.TemporaryDirectory(prefix=f'nears_rx_alg{alg}_') as tmp:
                    folder = Path(tmp)
                    note(f'[RX ALG{alg}] Waiting for PN lock: {name}')
                    send(conn, {'type': 'SYNC_LISTENING', 'id': name, 'alg': alg})
                    detect_sync(args.sync_timeout)
                    note('[RX] PN acquired; beginning separate file capture')
                    send(conn, {'type': 'SYNC_READY', 'id': name, 'alg': alg})
                    stopped = recv(inp, 'WARMUP_STOPPED')
                    if stopped.get('id') != name or stopped.get('alg') != alg:
                        raise RuntimeError('PN handoff failed')
                    proc, reader, errors = capture_start(folder / 'recording.pcm')
                    try:
                        send(conn, {'type': 'READY', 'id': name, 'alg': alg})
                        ended = recv(inp, 'END')
                        if ended.get('id') != name or ended.get('alg') != alg:
                            raise RuntimeError('Mismatched file END')
                        time.sleep(args.postroll)
                    finally:
                        capture_stop(proc, reader, errors, folder / 'recording.pcm', folder / 'rx_wire.wav')
                    note(f'[RX ALG{alg}] Offline decoding received audio: {name}')
                    stats = decode_recording(folder / 'rx_wire.wav', folder, alg,
                                             args.secret, args.wrong_secret, args.payload_gain,
                                             args.guard_amp, args.pn_gain_correction)
                    coverage = crop_and_save(folder, dirs, name, message, stats)
                    note(f'[RX ALG{alg}] {name}: coverage={coverage:.1%} missing={stats["missing_frames"]} lost={stats["lost_frames"]} errors={stats["correct_decode_errors"]}')
                    if coverage < args.min_coverage:
                        raise RuntimeError(f'Insufficient frame coverage ({coverage:.1%} < {args.min_coverage:.1%})')
                done += 1
                send(conn, {'type': 'DONE', 'id': name, 'alg': alg})
            note('RX finished:', done, 'files')


def local_test(args):
    src = Path(args.input)
    for alg in args.alg:
        with tempfile.TemporaryDirectory(prefix=f'nears_local_alg{alg}_') as tmp:
            folder = Path(tmp)
            info = prepare_input(src, folder / 'prepared.wav', args.preroll_frames, args.tail_frames)
            frames = encode_wire(folder / 'prepared.wav', folder / 'tx_wire.wav', alg,
                                 args.secret, args.payload_gain, args.guard_amp)
            note(f'LOCAL ALG{alg}: encoded {frames} frames')
            stats = decode_recording(folder / 'tx_wire.wav', folder, alg,
                                     args.secret, args.wrong_secret, args.payload_gain,
                                     args.guard_amp, args.pn_gain_correction)
            dirs = dataset_dirs(args.out, 'local', alg)
            coverage = crop_and_save(folder, dirs, clip_file_id(src.name, alg), info, stats)
            note(f'LOCAL ALG{alg}: coverage={coverage:.1%}, errors={stats["correct_decode_errors"]}')
    note('Local test finished:', args.out)


def cli():
    parser = argparse.ArgumentParser(description='NearS dataset over Discord/Telemost; TCP control, messenger-only audio')
    sub = parser.add_subparsers(dest='role', required=True)
    for role in ('tx', 'rx', 'local-test'):
        p = sub.add_parser(role)
        p.add_argument('--alg', default='1,2,3,5,6,7', help='Comma-separated algorithms')
        p.add_argument('--secret', default='4444')
        p.add_argument('--wrong-secret', default='4445')
        p.add_argument('--out', default='runs/messenger')
        p.add_argument('--service', choices=['discord', 'telemost'], default='discord')
        p.add_argument('--payload-gain', type=float, default=.8)
        p.add_argument('--guard-amp', type=float, default=.12)
        p.add_argument('--preroll-frames', type=int, default=150)
        p.add_argument('--tail-frames', type=int, default=100)
        p.add_argument('--pn-gain-correction', action='store_true')
        if role == 'tx':
            p.add_argument('--dataset', default='dataset/test_sounds')
            p.add_argument('--n-files', type=int)
            p.add_argument('--start', type=int)
            p.add_argument('--end', type=int)
            p.add_argument('--bind', default='0.0.0.0')
            p.add_argument('--port', type=int, default=PORT)
            p.add_argument('--warmup-drain', type=float, default=1.5,
                           help='Time to drain messenger audio buffered after PN warmup')
        elif role == 'rx':
            p.add_argument('--host', required=True)
            p.add_argument('--port', type=int, default=PORT)
            p.add_argument('--postroll', type=float, default=2.0)
            p.add_argument('--sync-timeout', type=float, default=90.0)
            p.add_argument('--min-coverage', type=float, default=0.0)
        else:
            p.add_argument('--input', required=True)
    args = parser.parse_args()
    args.alg = [x.strip() for x in args.alg.split(',') if x.strip()]
    if not args.alg or len(set(args.alg)) != len(args.alg) or any(x not in ALGOS for x in args.alg):
        parser.error('Invalid/duplicated algorithm numbers: use 1,2,3,5,6,7')
    if args.secret == args.wrong_secret:
        parser.error('--secret and --wrong-secret must differ')
    if not (0 < args.payload_gain <= 1 and 0 < args.guard_amp <= .5):
        parser.error('Invalid amplitude; payload-gain <=1, guard-amp <=0.5')
    if args.preroll_frames < CYCLE * 2 or args.tail_frames < 10:
        parser.error('Requires preroll-frames >=128 and tail-frames >=10')
    if args.role == 'rx' and not (0 <= args.min_coverage <= 1):
        parser.error('--min-coverage must be 0..1')
    if args.role == 'tx':
        if args.n_files is not None and args.n_files <= 0:
            parser.error('--n-files must be positive')
        if args.start is not None and args.end is not None and args.start > args.end:
            parser.error('start > end')
        if args.warmup_drain < 0:
            parser.error('--warmup-drain must be nonnegative')
    if args.role == 'tx':
        tx(args)
    elif args.role == 'rx':
        rx(args)
    else:
        local_test(args)


if __name__ == '__main__':
    cli()
