#!/usr/bin/env python3
"""One WAV per Discord experiment. TCP controls the session, NEVER carries encoded audio.

Place next to main.py, v2_timepack.py, VirtualDevices.py and crypto/.
TX builds a standalone encrypted wire WAV using unmodified main.py --input,
then plays it at real-time speed into TX_sink (Discord microphone TX_Microphone).
RX records Discord output from RX_sink.monitor and uses unmodified main.py
--input to extract encrypted, correct-key, and wrong-key WAVs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import socket
import subprocess
import sys
import threading
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from v2_timepack import FixedGuardSyncV1
from dataclasses import replace
from v2_timepack import SyncV1Config
from math import gcd

from VirtualDevices import PulseVirtualDevices, RX_SOURCE, TX_SINK

HERE = Path(__file__).resolve().parent
RATE = 48000
VOICE_RATE = 38400
PORT = 49777


def note(*args):
    print(*args, flush=True)


def send(sock, obj):
    sock.sendall((json.dumps(obj, ensure_ascii=False) + '\n').encode('utf-8'))


def recv(stream, expected=None):
    line = stream.readline()
    if not line:
        raise ConnectionError('TCP: remote side disconnected')
    msg = json.loads(line)
    if msg.get('type') == 'ERROR':
        raise RuntimeError('Remote error: ' + msg.get('reason', ''))
    if expected and msg.get('type') != expected:
        raise RuntimeError(f'TCP: expected {expected}, got {msg!r}')
    return msg


def run_main(*opts):
    cmd = [sys.executable, str(HERE / 'main.py'), *map(str, opts)]
    note('RUN:', ' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=HERE)


def wav_info(path):
    with wave.open(str(path), 'rb') as f:
        return f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()


def write_pcm16(path, samples, rate):
    x = np.asarray(samples, dtype=np.float64)
    data = (np.clip(x, -1.0, 1.0) * 32767).astype('<i2')
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(data.tobytes())


def read_mono(path, target_rate=None):
    with wave.open(str(path), 'rb') as f:
        if (f.getnchannels(), f.getsampwidth()) != (1, 2):
            raise ValueError(f'Expected mono PCM16 WAV: {path}')
        rate = f.getframerate()
        x = np.frombuffer(f.readframes(f.getnframes()), '<i2').astype(np.float64) / 32768
    if target_rate and rate != target_rate:
        k = gcd(rate, target_rate)
        x = resample_poly(x, target_rate // k, rate // k)
    return x, (target_rate or rate)


def make_input(src, target, preroll_frames, tail_frames):
    # Pre/post rolls carry PN guards but no useful audio, so RX can acquire lock.
    x, _ = read_mono(src, VOICE_RATE)
    original_samples = len(x)
    samples = original_samples + 3 * VOICE_RATE
    frames = math.ceil(samples / 768)
    padded = np.pad(x, (0, frames * 768 - original_samples))
    full = np.concatenate((np.zeros(preroll_frames * 768), padded,
                           np.zeros(tail_frames * 768)))
    write_pcm16(target, full, VOICE_RATE)
    return {'samples': samples, 'content_frames': frames,
            'start_frame': preroll_frames, 'total_frames': len(full) // 768}


def open_player():
    return subprocess.Popen(['pacat', '--playback', '--raw', f'--device={TX_SINK}',
                             f'--rate={RATE}', '--channels=1', '--format=s16le',
                             '--latency-msec=30'], stdin=subprocess.PIPE, bufsize=0)


def play_wire(path, proc):
    """Use the SAME PulseAudio stream for sync warmup and actual WAV."""
    with wave.open(str(path), 'rb') as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, RATE):
            raise ValueError('TX wire WAV must be PCM16 mono 48000 Hz')
        clock = time.monotonic()
        for i in range(math.ceil(f.getnframes() / 960)):
            data = f.readframes(960)
            if not data:
                break
            proc.stdin.write(data)
            delay = clock + (i + 1) * .020 - time.monotonic()
            if delay > 0:
                time.sleep(delay)
    if proc.poll() is not None:
        raise RuntimeError(f'pacat stopped: {proc.returncode}')


def warmup_loop(path, player, halt, errors):
    """Repeat exactly 64 PN frames (1.28 s), preserving the full 64-guard cycle."""
    try:
        with wave.open(str(path), 'rb') as f:
            data = f.readframes(f.getnframes())
        if len(data) != 64 * 960 * 2:
            raise RuntimeError('warmup must have exactly 64 960-sample wire frames')
        chunks = [data[i*1920:(i+1)*1920] for i in range(64)]
        i = 0
        clock = time.monotonic()
        while not halt.is_set():
            player.stdin.write(chunks[i % 64])
            i += 1
            delay = clock + i * .020 - time.monotonic()
            if delay > 0:
                halt.wait(delay)
    except Exception as exc:
        errors.append(exc)
        halt.set()


def capture_until_sync():
    """Run the same FixedGuardSyncV1 acquisition as live main.py RX."""
    base = SyncV1Config()
    k = RATE / 20000.0
    sample_fields = ('trackRadius','trackRecoveryRadius','trainRadius',
                     'trackContinuityRadius','trackChainOffsetSpread',
                     'maxTimingJump','maxCoreAdjust','gapRecoveryCoherence',
                     'gapRecoveryRadius','acquireScanStrideSamples')
    overrides = {field: int(round(getattr(base, field) * k)) for field in sample_fields}
    cfg = replace(base, rate=RATE, frameSamples=960, coreSamples=768,
                  guardSamples=192, **overrides)
    locked = threading.Event()
    sync = FixedGuardSyncV1(cfg, lambda *args: None,
                            lambda event: locked.set() if event.get('event') == 'acquired' else None)
    proc = subprocess.Popen(['parec', '--raw', f'--device={RX_SOURCE}',
                             f'--rate={RATE}', '--channels=1', '--format=s16le',
                             '--latency-msec=30'], stdout=subprocess.PIPE, bufsize=0)
    done = threading.Event()
    errors = []
    def detector():
        try:
            while not done.is_set():
                chunk = proc.stdout.read(4096)
                if not chunk:
                    break
                if len(chunk) % 2:
                    chunk = chunk[:-1]
                if chunk and not locked.is_set():
                    sync.push(np.frombuffer(chunk, dtype='<i2').astype(np.float32)/32768,
                              time.monotonic())
        except Exception as exc:
            errors.append(exc)
            done.set()
    thread = threading.Thread(target=detector, daemon=True)
    thread.start()
    return proc, thread, done, locked, errors


def stop_sync_capture(proc, thread, done):
    done.set()
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill(); proc.wait()
    thread.join(timeout=3)
    if thread.is_alive():
        raise RuntimeError('PN sync capture thread did not stop')

def capture_start(path):
    # stdout is drained continuously to avoid blocking Discord audio acquisition.
    f = open(path, 'wb')
    proc = subprocess.Popen(['parec', '--raw', f'--device={RX_SOURCE}',
                             f'--rate={RATE}', '--channels=1', '--format=s16le',
                             '--latency-msec=30'], stdout=subprocess.PIPE, bufsize=0)
    def drain():
        try:
            while True:
                block = proc.stdout.read(8192)
                if not block:
                    break
                f.write(block)
        finally:
            f.close()
    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    time.sleep(.35)
    if proc.poll() is not None:
        raise RuntimeError('parec exited immediately; check Discord output device RX_sink')
    return proc, reader


def capture_stop(proc, reader, pcm_path, wav_path):
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    reader.join(timeout=3)
    if reader.is_alive():
        raise RuntimeError('Capture reader did not terminate')
    with wave.open(str(wav_path), 'wb') as out, open(pcm_path, 'rb') as inp:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        while True:
            block = inp.read(1024 * 1024)
            if not block:
                break
            out.writeframes(block)
    pcm_path.unlink(missing_ok=True)
    if wav_info(wav_path)[3] < 960:
        raise RuntimeError('Discord input captured less than 20ms of audio')


def crop_outputs(rx_dir, result_dir, info):
    """Rebuild each branch on the TX frame timeline, not on recording timestamps.

    main.py RX writes one 768-sample block per emitted frame and a matching CSV
    row carrying the absolute *session* frame index.  The CSV is the source of
    truth for alignment.  A lost frame is kept as received (normally zeros);
    a never-emitted frame is zero-filled at its proper position.  Audio before
    the expected first content frame and after the last is discarded.

    Do NOT align each branch separately by waveform correlation: the ciphertext
    and wrong-key branch can have no correlation with the original speech.
    """
    frame_size = VOICE_RATE // 50
    start_frame = int(info['start_frame'])
    frames = int(info['content_frames'])
    samples = int(info['samples'])
    assert frame_size == 768 and frames == (samples + frame_size - 1) // frame_size
    if frames < 1:
        raise ValueError('Empty content cannot be segmented')
    stop_frame = start_frame + frames

    frame_csv = rx_dir / 'frames.csv'
    with frame_csv.open(newline='', encoding='utf-8') as fp:
        records = list(csv.DictReader(fp))
    indices = []
    statuses = []
    for row in records:
        indices.append(int(row['frame']))
        statuses.append(row.get('status', ''))
    # After PN REACQUIRE the synchronizer can re-emit a frame number.
    # The WAV contains one block per CSV row; keep the row-to-audio mapping intact.
    # Prefer a usable 'ok' block; if both are usable, keep the first one.
    frame_positions = {}
    duplicates = 0
    for pos, idx in enumerate(indices):
        previous = frame_positions.get(idx)
        if previous is None:
            frame_positions[idx] = pos
        else:
            duplicates += 1
            if statuses[previous] != 'ok' and statuses[pos] == 'ok':
                frame_positions[idx] = pos
    if duplicates:
        note(f'WARNING: RX emitted {duplicates} repeated frame indices; '
             'using one row per index (prefer status=ok)')

    expected_indices = range(start_frame, stop_frame)
    missing = [idx for idx in expected_indices if idx not in frame_positions]
    lost = [idx for idx in expected_indices if idx in frame_positions and
            statuses[frame_positions[idx]] != 'ok']
    stats = {
        'expected_samples': samples,
        'expected_content_frames': frames,
        'start_frame': start_frame,
        'end_frame_exclusive': stop_frame,
        'rx_emitted_frames': len(records),
        'rx_duplicate_frames': duplicates,
        'rx_first_frame': min(indices) if indices else None,
        'rx_last_frame': max(indices) if indices else None,
        'missing_frame_count': len(missing),
        'lost_frame_count': len(lost),
        'missing_frame_indices': missing[:100],
        'lost_frame_indices': lost[:100],
        'discarded_emitted_frames': sum(idx < start_frame or idx >= stop_frame for idx in indices),
        'missing_frame_indices_truncated': len(missing) > 100,
        'lost_frame_indices_truncated': len(lost) > 100,
        'frame_alignment': 'pn_frame_index',
    }
    for branch in ('cipher', 'correct', 'wrong'):
        x, rate = read_mono(rx_dir / f'rx_{branch}.wav')
        if rate != VOICE_RATE:
            raise RuntimeError(f'Unexpected {branch} rate {rate} (expected {VOICE_RATE})')
        if len(x) != len(records) * frame_size:
            raise RuntimeError(f'{branch}: {len(x)} samples but CSV has {len(records)} frames')
        aligned = np.zeros(frames * frame_size, dtype=np.float64)
        for frame_num in expected_indices:
            pos = frame_positions.get(frame_num)
            if pos is None or statuses[pos] != 'ok':
                # Drop the decoder output for missing/lost frames in ALL branches.
                # Some ciphers turn a zero ciphertext frame into nonzero audio.
                continue
            relative = frame_num - start_frame
            aligned[relative*frame_size:(relative+1)*frame_size] = x[pos*frame_size:(pos+1)*frame_size]
        write_pcm16(result_dir / f'{branch}.wav', aligned[:samples], VOICE_RATE)
    stats['exact_output_samples'] = samples
    stats['alignment_warning'] = (
        'Missing frames or lost PN sync: verify RX session frame origin; PN phase repeats every 64 frames'
        if missing or lost else None
    )
    return stats


def common_cmd(args):
    return ['--key-file', args.key_file, '--cipher', args.cipher,
            '--operation', args.operation, '--wire-rate', RATE,
            '--tx-gain', args.tx_gain, '--guard-amp', args.guard_amp,
            '--pilot-seconds', 0]


BRANCHES = (
    ('cipher', 'encrypted_after_discord'),
    ('correct', 'decrypted_correct'),
    ('wrong', 'decrypted_wrong'),
)


def datasets_dir(root):
    base = Path(root).resolve() / 'datasets'
    for _, dirname in BRANCHES:
        (base / dirname).mkdir(parents=True, exist_ok=True)
    return base


def tx(args):
    paths = sorted(p for p in Path(args.dataset).glob('*.wav') if p.is_file())
    if args.n_files is not None:
        paths = paths[:args.n_files]
    paths = paths[131:]
    if not paths:
        raise RuntimeError(f'No WAV files found in {args.dataset}')
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.bind, args.port))
    server.listen(1)
    devices = None
    try:
        if not args.reuse_devices:
            devices = PulseVirtualDevices()
            devices.start()
        note(f'TX: {len(paths)} files. Set Discord microphone to TX_Microphone.')
        note(f'TCP server on {args.bind}:{args.port}; waiting for RX...')
        conn, addr = server.accept()
        with conn:
            stream = conn.makefile('r', encoding='utf-8')
            try:
                hello = recv(stream, 'HELLO')
                if (hello['cipher'], hello['operation'], hello['rate']) != (args.cipher, args.operation, RATE):
                    send(conn, {'type':'ERROR', 'reason':'cipher/operation/wire-rate mismatch'})
                    raise RuntimeError('RX parameters mismatch')
                send(conn, {'type':'HELLO_OK', 'count': len(paths)})
                if sys.stdin.isatty() and not args.reuse_devices:
                    input('TX: select TX_Microphone in Discord, then press ENTER > ')
                for i, src in enumerate(paths, start=131):
                    name = f'{i:04d}_{src.stem}'
                    with tempfile.TemporaryDirectory(prefix='discord_tx_') as tmp:
                        folder = Path(tmp)
                        prepared = folder / 'prepared.wav'
                        info = make_input(src, prepared, args.preroll_frames, args.tail_frames)
                        info.update({'type':'FILE', 'id':name, 'source_name':src.name, 'index':i})
                        note(f'[{i+1}/{len(paths)}] Encoding {src.name}')
                        run_main('tx', '--input', prepared, '--out', folder / 'encode', *common_cmd(args))
                        # Warmup waveform: 64 guard-bearing frames, repeatedly played until RX locks.
                        sync_wav = folder / 'sync64.wav'
                        write_pcm16(sync_wav, np.zeros(64 * 768), VOICE_RATE)
                        run_main('tx', '--input', sync_wav, '--out', folder / 'sync', *common_cmd(args))
                        send(conn, info)
                        ready = recv(stream, 'SYNC_LISTENING')
                        if ready.get('id') != name:
                            raise RuntimeError(f'TCP sync listening mismatch: {ready}')
                        player = open_player()
                        halt = threading.Event(); errors = []
                        thread = threading.Thread(target=warmup_loop,
                            args=(folder / 'sync' / 'tx_wire.wav', player, halt, errors), daemon=True)
                        thread.start()
                        try:
                            sync_reply = recv(stream)
                            if sync_reply.get('type') != 'SYNC_READY' or sync_reply.get('id') != name:
                                raise RuntimeError(f'TCP unexpected sync response: {sync_reply}')
                            note(f'[{i+1}/{len(paths)}] RX acquired PN sync; preparing audio capture...')
                            halt.set(); thread.join(timeout=5)
                            if thread.is_alive() or errors:
                                raise RuntimeError(f'PN warmup failed: {errors}')
                            # Stop the pre-sync pattern before opening the file capture.
                            # Otherwise the offline decoder may mistake warmup frames
                            # for the first frames of this independently indexed WAV.
                            send(conn, {'type':'WARMUP_STOPPED', 'id':name})
                            ready = recv(stream, 'READY')
                            if ready.get('id') != name:
                                raise RuntimeError(f'TCP READY mismatch: {ready}')
                            # Keep pacat/PulseAudio stream OPEN across the short handoff.
                            note(f'[{i+1}/{len(paths)}] Playing {src.name} through Discord...')
                            play_wire(folder / 'encode' / 'tx_wire.wav', player)
                            send(conn, {'type':'END', 'id':name})
                            response = recv(stream, 'DONE')
                            if response.get('id') != name:
                                raise RuntimeError(f'TCP DONE mismatch: {response}')
                            note(f'[{i+1}/{len(paths)}] RX saved: {name}')
                        finally:
                            halt.set(); thread.join(timeout=3)
                            if player.stdin and not player.stdin.closed:
                                player.stdin.close()
                            try:
                                player.wait(timeout=4)
                            except subprocess.TimeoutExpired:
                                player.kill(); player.wait()
                send(conn, {'type':'FINISH'})
                note('TX dataset complete.')
            finally:
                stream.close()
    finally:
        server.close()
        if devices:
            devices.stop()


def rx(args):
    result = datasets_dir(args.out)
    devices = None
    try:
        if not args.reuse_devices:
            devices = PulseVirtualDevices()
            devices.start()
        note('RX: Set Discord speakers/output to RX_sink, then connect to TX.')
        if sys.stdin.isatty() and not args.reuse_devices:
            input('RX: select RX_sink in Discord, then press ENTER > ')
        with socket.create_connection((args.host, args.port), timeout=30) as conn:
            conn.settimeout(None)
            stream = conn.makefile('r', encoding='utf-8')
            try:
                send(conn, {'type':'HELLO', 'cipher':args.cipher, 'operation':args.operation, 'rate':RATE})
                hello = recv(stream, 'HELLO_OK')
                note('RX connected. Expected files:', hello['count'])
                completed = 0
                while True:
                    msg = recv(stream)
                    if msg['type'] == 'FINISH':
                        break
                    if msg['type'] != 'FILE':
                        raise RuntimeError(f'Unexpected message {msg}')
                    name = msg['id']
                    with tempfile.TemporaryDirectory(prefix='discord_rx_') as tmp:
                        folder = Path(tmp)
                        note(f'RX waiting for live PN acquisition: {name} ...')
                        proc, listener, done, locked, errors = capture_until_sync()
                        try:
                            send(conn, {'type':'SYNC_LISTENING', 'id':name})
                            locked.wait()
                            if errors:
                                raise RuntimeError(f'PN capture failed: {errors}')
                            note(f'RX PN sync ACQUIRED for {name}; telling TX to start file')
                            send(conn, {'type':'SYNC_READY', 'id':name})
                            stopped = recv(stream, 'WARMUP_STOPPED')
                            if stopped.get('id') != name:
                                raise RuntimeError('TCP warmup handoff mismatch')
                        finally:
                            stop_sync_capture(proc, listener, done)
                        # Begin a new file-only capture AFTER pre-sync has stopped.
                        # TX sends independent WAV frames only after our READY.
                        pcm_path = folder / 'recording.pcm'
                        proc, reader = capture_start(pcm_path)
                        try:
                            send(conn, {'type':'READY', 'id':name})
                            end = recv(stream, 'END')
                            if end.get('id') != name:
                                raise RuntimeError('TCP file-id mismatch')
                            time.sleep(args.postroll)
                        finally:
                            capture_stop(proc, reader, pcm_path, folder / 'rx_wire.wav')
                        note(f'RX offline decoding {name}...')
                        run_main('rx', '--input', folder / 'rx_wire.wav', '--out', folder / 'decode', *common_cmd(args))
                        with (folder / 'decode' / 'summary.json').open(encoding='utf-8') as fp:
                            sync_stats = json.load(fp)
                        if sync_stats.get('acquisitions', 0) < 1:
                            raise RuntimeError(f'File PN sync not acquired: {name}; '
                                               'Discord must stay active during handoff')
                        alignment = crop_outputs(folder / 'decode', folder, msg)
                        for branch, dirname in BRANCHES:
                            shutil.copyfile(folder / f'{branch}.wav', result / dirname / f'{name}.wav')
                        note('RX saved:', name, 'missing_frames=', alignment['missing_frame_count'],
                             'lost_frames=', alignment['lost_frame_count'])
                    completed += 1
                    send(conn, {'type':'DONE', 'id':name, 'status':'ok'})
                note('RX dataset complete:', completed)
            finally:
                stream.close()
    finally:
        if devices:
            devices.stop()


def local_test(args):
    """Offline single-file test, emits only the three dataset WAV files."""
    src = Path(args.input)
    result = datasets_dir(args.out)
    name = f'0000_{src.stem}'
    with tempfile.TemporaryDirectory(prefix='discord_local_') as tmp:
        folder = Path(tmp)
        info = make_input(src, folder / 'prepared.wav', args.preroll_frames, args.tail_frames)
        run_main('tx', '--input', folder / 'prepared.wav', '--out', folder / 'tx', *common_cmd(args))
        run_main('rx', '--input', folder / 'tx' / 'tx_wire.wav', '--out', folder / 'rx', *common_cmd(args))
        alignment = crop_outputs(folder / 'rx', folder, info)
        for branch, dirname in BRANCHES:
            shutil.copyfile(folder / f'{branch}.wav', result / dirname / f'{name}.wav')
    note('Local test finished:', name, 'missing_frames=', alignment['missing_frame_count'],
         'lost_frames=', alignment['lost_frame_count'])
    note('Datasets:', result)


def cli():
    p = argparse.ArgumentParser(description='Per-file Discord dataset TX/RX with TCP control; audio only through Discord')
    sub = p.add_subparsers(dest='role', required=True)
    for role in ('tx', 'rx', 'local-test'):
        q = sub.add_parser(role)
        q.add_argument('--key-file', required=True)
        q.add_argument('--cipher', default='stft')
        q.add_argument('--operation', default='shuffle')
        q.add_argument('--tx-gain', type=float, default=.95)
        q.add_argument('--guard-amp', type=float, default=.04)
        q.add_argument('--out', required=True, help='Output root, contains only datasets/ on RX')
        q.add_argument('--preroll-frames', type=int, default=150, help='3 s PN before file data')
        q.add_argument('--tail-frames', type=int, default=50, help='1 s encrypted tail for draining codec')
        if role == 'tx':
            q.add_argument('--dataset', required=True)
            q.add_argument('--n-files', type=int, default=None)
            q.add_argument('--bind', default='0.0.0.0')
            q.add_argument('--port', type=int, default=PORT)
            q.add_argument('--reuse-devices', action='store_true')
        elif role == 'rx':
            q.add_argument('--host', required=True, help='TX IP address (reachable by TCP)')
            q.add_argument('--port', type=int, default=PORT)
            q.add_argument('--postroll', type=float, default=2.0)
            q.add_argument('--min-coverage', type=float, default=0.90,
                           help='Minimum fraction of useful PN frames before saving (default 90%%)')
            q.add_argument('--reuse-devices', action='store_true')
        else:
            q.add_argument('--input', required=True)
    args = p.parse_args()
    if args.preroll_frames < 100 or args.tail_frames < 10:
        p.error('preroll-frames >= 100 and tail-frames >= 10 required')
    if not 0 < args.tx_gain <= 1 or not 0 < args.guard_amp <= 1:
        p.error('gain must be within (0,1]')
    if args.role == 'tx':
        if args.n_files is not None and args.n_files <= 0:
            p.error('--n-files must be positive')
        tx(args)
    elif args.role == 'rx':
        rx(args)
    else:
        local_test(args)


if __name__ == '__main__':
    cli()
