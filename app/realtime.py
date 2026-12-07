import numpy as np
import argparse
import argparse
import csv
import json
import os
import select
import shutil
import subprocess as sp
import sys
import threading
import time
import wave
from pathlib import Path
import subprocess
from app.sync import getGuards
import ast
from functools import lru_cache
from pathlib import Path
from importlib import import_module
from app.sync import Synchronizer, getGuards
TX_SINK = "tx_enc_sink"
TX_SOURCE="tx_mic"
RX_SINK="rx_sink"
FS=16000
RATE=20000
PAYLOAD_SIZE = 320

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'


def pactl(*args):
    return subprocess.check_output(["pactl", *args], text=True).strip()

def get_device(type, value=None):
    names = [r.split()[1] for r in pactl('list', 'short', type).splitlines() if len(r.split()) > 1]
    if(value):
        if(value not in names):
            raise ValueError(f'shitted device')
        return value
    label = 'Default Source:' if type == 'sources' else 'Default Sink:'
    default = next((r.split(':', 1)[1].strip() for r in pactl('info').splitlines() if r.startswith(label)), None)
    cocked = {'tx_mic', 'rx_sink', 'tx_enc_sink'}
    if(default in names and default not in cocked and not default.endswith('.monitor')):
        return default
    matches = [name for name in names if name.startswith(('alsa_', 'bluez_')) and not name.endswith('.monitor')]
    if(not matches):
        raise RuntimeError(f'no device {type}')
    return matches[0]

def startInput(file_path, source_name, rate): # запускает получение в внешнем процессе, из виртуалки или файла
    if file_path:
        if not Path(file_path).is_file(): 
            raise FileNotFoundError(file_path)
        if not shutil.which('ffmpeg'): 
            raise RuntimeError('File input needs ffmpeg: sudo apt install ffmpeg')
        cmd = ['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-i',str(file_path), '-map','0:a:0','-vn','-ac','1','-ar',str(rate),'-f','s16le','-acodec','pcm_s16le','pipe:1']
    else:
        cmd = ['parec','--raw','--format=s16le','--channels=1','--rate='+str(rate),'--device='+source_name]
    return sp.Popen(cmd,stdout=sp.PIPE,bufsize=0)

def start_player(sink, rate): # Запускает paplay, че то надо отладить, не все выводит
    return sp.Popen(['paplay','--raw','--format=s16le','--channels=1','--rate='+str(rate), '--device='+sink],stdin=sp.PIPE,bufsize=0)

def processInput(stop, mod, capture, allowMod):
    while not stop.is_set():
        try:
            ready, _, _= select.select([sys.stdin],[],[],0.2)
        except (OSError, ValueError):
            return


        
        if not ready:
            continue

        line=sys.stdin.readline()

        if not line:
            return

        
        input = line.strip().lower()
        if allowMod and input in ('1','2','3'):
            mod[0] = {'1': 'raw','2':'correct','3': 'wrong'}[input]
            print('[RX] mode =', mod[0], flush=True)
        elif input in (''):
            stop.set()
            if capture and capture.poll() is None:
                capture.terminate()
            return

def setupWav(path, rate):
    wav = wave.open(str(path), 'wb')
    wav.setsampwidth(2)
    wav.setnchannels(1)
    wav.setframerate(rate)
    return wav

def readNBytes(src, count):
    buffer = bytearray()
    while(len(buffer) < count):
        byte = src.read(count - len(buffer))
        if not byte:
            break
        buffer.extend(byte)
    return bytes(buffer)

def intToFloats(data):
    return np.asarray(data, dtype='<i2').astype(np.float32) / 32768

def floatToInts(x): # из флот в инты
    return np.clip(np.rint(np.clip(np.asarray(x, dtype=np.float64), -1, 1) * 32768), -32768, 32767).astype('<i2')

def stop_proc(proc, play=False):
    if proc is None:
        return
    if play and proc.stdin:
        try:
            proc.stdin.close()
        except (OSError, BrokenPipeError):
            pass
        try:
            proc.wait(timeout=3)
        except sp.TimeoutExpired:
            pass
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=2)
    except sp.TimeoutExpired:
        proc.kill()
        proc.wait()



def tx(args):

    root = Path(args.out).resolve()
    micro = get_device('sources') if not args.source_file else None
    cipher = getCipher(args)
    batch = int(getattr(cipher, 'encode_batch_size', 1))
    root.mkdir(parents=True, exist_ok=True)
    guards = np.asarray(getGuards(), dtype=np.float32)
    stop = threading.Event()
    capture = None
    player = None
    count = 0
    cpu = 0.0
    source_done = False
    try:
        with VirtualDevice("tx"):
            print('\ntx micro ready: NearS_TX_Microphone (pulse source tx_mic)')
            print('press Enter')
            input('[TX] ENTER >>>>> START')
            capture = startInput(args.source_file, micro, FS)
            player = start_player(TX_SINK,RATE)
            threading.Thread(target=processInput,args=(stop, None, capture, False), daemon=True).start()
            print('[TX] started',flush=True)
            with setupWav(root/'tx_original_16k.wav',FS) as original, setupWav(root/'tx_wire_20k.wav',RATE) as sent:
                while not stop.is_set():
                    signal = readNBytes(capture.stdout, PAYLOAD_SIZE * 2 * batch)
                    if(not signal or stop.is_set()):
                        break
                    if(len(signal) % 2):
                        raise ValueError("4etnoe kol-vo mcm16 bytes")
                    if (len(signal) < PAYLOAD_SIZE * 2 * batch):
                        if(not args.source_file):
                            break
                        signal += b'\0' * (PAYLOAD_SIZE * 2 * batch - len(signal))
                    samples = intToFloats(np.frombuffer(signal, dtype='<i2')).reshape(batch, PAYLOAD_SIZE)
                    indeces = np.arange(count, count+batch, dtype=np.int64)
                    started = time.perf_counter()
                    encrypted = (cipher.encode_batch(samples, indeces) if batch > 1 else np.asarray([cipher.encode(samples[0], count)]))
                    cpu += time.perf_counter() - started
                    encrypted = np.asarray(encrypted, dtype=np.float32)
                    if (encrypted.shape!=(batch, PAYLOAD_SIZE)):
                        raise ValueError('cipher payload must be (batch,320), got '+str(encrypted.shape))
                    wire = b''.join(floatToInts(np.r_[encrypted[j] * args.payload_gain, guards[int(index) % 64] * args.guard_amp]).tobytes() for j, index in enumerate(indeces))
                    original.writeframes(signal)
                    sent.writeframes(wire)
                    player.stdin.write(wire)
                    count += batch
                    if(count // 250 != (count-batch) // 250):
                        print('[TX] frames=%d seconds=%.1f avg_cipher_ms/frame=%.2f' % (count, count / 50.0, cpu * 1000 / max(1, count)), flush=True)
            if (args.source_file and player and not stop.is_set()):
                try:
                    player.stdin.close()
                    player.wait()
                except (OSError, BrokenPipeError):
                    pass
                player = None
            source_done = not stop.is_set()
            if (source_done):
                print('[TX] finished',flush=True)
    except (KeyboardInterrupt,BrokenPipeError):
        pass
    finally:
        stop.set()
        stop_proc(capture)
        stop_proc(player, True)
        cipher.close()
        summary = dict(frames = count, source_completed = source_done, encode_cpu_sec = cpu, source_file = args.source_file, wire_rate = RATE)
        (root/'summary.json').write_text(json.dumps(summary, indent=2))
        print('[TX] output:',root,flush=True)

        # encode batch size

def synchronize(onFrame, onEvent): # make_sync
    return Synchronizer(onFrame, onEvent)


def rx(args):
    root = Path(args.out).resolve()
    speaker = get_device('sinks')
    cipher = getCipher(args)
    root.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    mode = [args.listen_mode]
    capture = None
    player = None
    sync = None
    stats = dict(ok=0, lost=0, decoded=0, decode_errors=0, decode_cpu_sec=0.0, rx_samples=0, selected_mode=args.listen_mode, core_adjusted=0, core_adjust_max_abs=0, estimated_guards=0)
    gain_state = [1.0]
    guards = np.asarray(getGuards(), np.float32) if args.pn_gain_correction else None
    try:
        with (VirtualDevice('rx')):
            print('\n[RX READY] ready: NearS_RX rx_sink')
            input('[RX] ENTER >>>>> START')
            capture = startInput(None, RX_SINK+'.monitor', RATE)
            player = start_player(speaker,FS)
            threading.Thread(target=processInput, args = (stop, mode, capture, True), daemon=True).start()
            with setupWav(root/'rx_incoming_20k.wav', RATE) as incoming, setupWav(root/'rx_cipher_16k.wav', FS) as cipher_wav, setupWav(root/'rx_listened_16k.wav',FS) as listened, (root/'frames.csv').open('w',newline='') as csv_f, (root/'events.jsonl').open('w') as events:
                writer = csv.writer(csv_f)
                writer.writerow(['frame_index','status','corr','mode','decode_ms','guard_source','core_input_samples','core_correction_samples','recovered_gap','pn_gain'])




                def frame(index,packet,status,meta):
                    index = int(index)
                    valid = status == 'ok'
                    stats['ok' if valid else 'lost'] += 1
                    correction = meta.get('core_correction_samples')
                    if (correction not in ('', None)):
                        correction = int(correction)
                        stats['core_adjusted'] += int(correction != 0)
                        stats['core_adjust_max_abs'] = max(stats['core_adjust_max_abs'], abs(correction))
                    stats['estimated_guards'] += int(meta.get('guard_source') == 'estimated')
                    if (valid and guards is not None and meta.get('guard_pos') is not None):
                        pos = int(meta['guard_pos'])
                        observed = sync.buffer.part(pos, pos + 80)
                        if observed is not None:
                            reference = guards[index % 64] * args.guard_amp
                            estimate = float(np.dot(observed, reference) / max(1e-10, np.dot(reference, reference)))
                            quality = float(meta.get('corr') or 0.0)
                            if (quality >= 0.45 and 0.25 <= estimate <= 4.0):
                                gain_state[0] = 0.85 * gain_state[0] + 0.15 * estimate
                    gain = gain_state[0] if args.pn_gain_correction else 1.0
                    wire = np.clip(np.asarray(packet, dtype=np.float32)[:PAYLOAD_SIZE] / (args.payload_gain * gain), -1, 1) if valid else np.zeros(PAYLOAD_SIZE, dtype=np.float32)
                    cipher_wav.writeframes(floatToInts(wire).tobytes())
                    current = mode[0]
                    started = time.perf_counter()
                    try:
                        if (current == 'raw'):
                            decoded = wire
                        elif (not valid):
                            decoded = np.zeros(PAYLOAD_SIZE, dtype=np.float32)
                            decoded = cipher.decode_lost(index) if hasattr(cipher, 'decode_lost') else np.zeros(PAYLOAD_SIZE, dtype=np.float32)
                        else:
                            target = index +  (64 if current=='wrong' else 0)
                            decoded = (cipher.decode_frame(wire,target) if hasattr(cipher, 'decode_frame') else cipher.decode(wire, target))
                            stats['decoded'] += 1
                        decoded = np.asarray(decoded, dtype=np.float32).reshape(PAYLOAD_SIZE)
                    except Exception as e:
                        stats['decode_errors'] += 1
                        decoded = np.zeros(PAYLOAD_SIZE, np.float32)
                        if (stats['decode_errors'] <= 5):
                            print('[RX] decode errr', index, repr(e), flush=True)
                    dt = time.perf_counter() - started
                    stats['decode_cpu_sec'] += dt
                    b = floatToInts(decoded).tobytes()
                    listened.writeframes(b)
                    if(player):
                        try:
                            player.stdin.write(b)
                        except BrokenPipeError:
                            stop.set()
                    writer.writerow([index, status, meta.get('corr',''), current, round(dt * 1000, 3), meta.get('guard_source',''), meta.get('core_input_samples',''), meta.get('core_correction_samples',''), meta.get('recovered_gap',''), round(gain, 6)])
                    if (stats['ok'] + stats['lost']) % 250 == 0:
                        print('[RX] ok=%d lost=%d decoded=%d mode=%s'%(stats['ok'], stats['lost'], stats['decoded'], current), flush=True)




                def on_event(ev):
                    if (hasattr(cipher,'on_sync_event')):
                        cipher.on_sync_event(ev)
                    events.write(json.dumps(ev, default=str) + '\n')



                sync = synchronize(frame, on_event)

                while not stop.is_set():
                    b = readNBytes(capture.stdout,2*173)
                    if (len(b) < 2 * 173):
                        if (b and len(b) % 2 == 0):
                            incoming.writeframes(b)
                            sync.push(intToFloats(np.frombuffer(b, dtype='<i2')), time.monotonic())
                            stats['rx_samples'] += len(b) // 2
                        break
                    incoming.writeframes(b)
                    sygnal = intToFloats(np.frombuffer(b, dtype='<i2'))
                    sync.push(sygnal, time.monotonic())
                    stats['rx_samples'] += len(sygnal)
                if (sync and not stop.is_set()):
                    sync.finish()
                stats['selected_mode'] = mode[0]
                
    except (KeyboardInterrupt,BrokenPipeError):
        pass
    finally:
        stop.set()
        stop_proc(capture)
        stop_proc(player,True)
        cipher.close()
        if (sync):
            stats.update(sync_stats = sync.stats, final_state = sync.state, last_frame = sync.lastFrame)
        if args.pn_gain_correction:
            stats['pn_gain_final'] = round(gain_state[0], 6)
        (root/'summary.json').write_text(json.dumps(stats, indent = 2, default = str))
        print('[RX] Output:',root,flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', required=True, choices=['tx','rx'])
    parser.add_argument('--alg', choices=['1','2','3','5','6','7','8'], required=True)
    parser.add_argument('--listen-mode', choices=['raw','correct','wrong'], default='correct')
    parser.add_argument('--src-file', '--source-file', dest='source_file')
    parser.add_argument('--payload-gain', type=float, default=1.0)
    parser.add_argument('--secret', default=4444)
    parser.add_argument('--guard-amp', default=0.12, type=float)
    parser.add_argument('--pn-gain-correction', action='store_true')
    parser.add_argument('--out', default='/tmp/nears')

    args = parser.parse_args()
    if(args.payload_gain > 1 or args.payload_gain <= 0 or args.guard_amp > 0.5 or args.guard_amp <= 0):
        parser.error('Invalid guard-amp or payload-gain')
    if(args.role == 'rx'):
        rx(args)
    elif(args.role == 'tx'):
        tx(args)

def getCipher(args):
    modules = {
        '1': 'algoss.alg1_sim.adapter',
        '2': 'algoss.alg2_wavelet.adapter',
        '3': 'algoss.alg3_lossless.adapter',
        '5': 'algoss.alg5_emd.adapter',
        '6': 'algoss.alg6_wht.adapter',
        '7': 'algoss.alg7_kra.adapter',
        '8': 'algoss.alg8_aes.adapter'
    }
    Cipher = import_module(modules[args.alg]).Cipher
    return Cipher(args.secret)

class VirtualDevice:

    def __init__(self, role):
        self.owned=[]
        self.role=role

    def __enter__(self):
        tokens = ("source_name=tx_mic", "sink_name=tx_enc_sink") if self.role == "tx" else ("sink_name=rx_sink",)
        rows = []
        for line in pactl("list", "short", "modules").splitlines():
            cols = line.split(maxsplit=2)
            if len(cols) < 2:
                continue
            if any(token in line for token in tokens):
                rows.append((cols[0], line))


        if self.role == "tx":
            rows.sort(key=lambda row: "source_name=tx_mic" not in row[1])
        for module_id, line in rows:
            result = subprocess.run(["pactl", "unload-module", module_id], capture_output=True, text=True)
            if result.returncode:
                print(f"cant unload module {module_id}: {result.stderr.strip()}", file=sys.stderr)
            else:
                print(f"removed old {self.role} module:{module_id}")
        try:
            if self.role == "tx":
                self.load("module-null-sink", f"sink_name={TX_SINK}", "sink_properties=device.description=NearS_TX")
                self.load("module-remap-source", f"master={TX_SINK}.monitor", f"source_name={TX_SOURCE}", "source_properties=device.description=NearS_TX_Microphone")
                print("\ntx virt micro created: NearS_TX_Microphone (tx_mic)", flush=True)
            else:
                self.load("module-null-sink", f"sink_name={RX_SINK}", "sink_properties=device.description=NearS_RX")
                print("\nrx speakers created: NearS_RX (rx_sink)", flush=True)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def load(self, type, *args):
        moduleId = pactl("load-module", type, *args)
        self.owned.append(moduleId)
        return moduleId

    def __exit__(self, *args):
        for module_id in reversed(self.owned):
            subprocess.run(["pactl", "unload-module", module_id], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.owned.clear()
        print(f"\n{self.role.upper()} virtual devices remved", flush=True)





@lru_cache(maxsize=8)
def load_source(path):
    path=Path(path).resolve()
    tree=ast.parse(path.read_text(encoding='utf-8'),str(path))
    kept=[]
    for node in tree.body:
        if isinstance(node,ast.Import):
            names=[a.name for a in node.names]
            if 'script.utils' in names or 'matplotlib.pyplot' in names or (path.name=='script_wavelet.py' and 'pywt' in names):continue
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call):
            f=node.value.func
            if isinstance(f,ast.Attribute) and f.attr=='reload':continue
        if isinstance(node,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='me' for x in node.targets):continue
        if isinstance(node,ast.If) and isinstance(node.test,ast.Compare) and isinstance(node.test.left,ast.Name) and node.test.left.id=='__name__':continue
        kept.append(node)
    tree.body=kept
    for node in ast.walk(tree):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if isinstance(dec,ast.Call) and isinstance(dec.func,ast.Name) and dec.func.id=='njit':
                    for kw in dec.keywords:
                        if kw.arg=='cache':kw.value=ast.Constant(False)
    ast.fix_missing_locations(tree)
    ns={'__file__':str(path),'__name__':'_nears_loaded_'+path.stem}
    flags = __import__('__future__').annotations.compiler_flag if path.parent.name in ('alg2_wavelet', 'alg5_emd') else 0
    exec(compile(tree, str(path), 'exec', flags=flags), ns)
    return ns


if __name__ == '__main__':
    main()