
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['MALLOC_ARENA_MAX'] = '2'
os.environ['OMP_WAIT_POLICY'] = 'PASSIVE'
os.environ['MPLBACKEND'] = 'Agg'
import argparse
import importlib
import multiprocessing as mp
import sys
import time
import traceback
from collections import Counter, deque
from dataclasses import dataclass
from multiprocessing.connection import wait
from pathlib import Path
ALG = {
    '1': ('algoss.alg1_sim.script1', 'test_1_run', 'alg1_sim'),
    '2': ('algoss.alg2_wavelet.script_wavelet', 'test_2_run', 'alg2_wavelet'),
    '3': ('algoss.alg3_lossless.script_lossless', 'test_3_run', 'alg3_lossless'),
    '5': ('algoss.alg5_emd.emd_v3', 'test_5_run', 'alg5_emd'),
    '6': ('algoss.alg6_wht.wht_v3', 'test_6_run', 'alg6_wht'),
    '7': ('algoss.alg7_kra.test_realtime', 'test_7_run', 'alg7_kra')
}


def perfOne(alg, i, root, fmt, bitrate, fn):
    dirname = ALG[alg][2]
    source = root / 'dataset' / 'test_sounds' / ('test_sound%d.wav' % i)
    encrypted = root / 'algoss' / dirname / 'test_encrypted' / ('enc%d.wav' % i)
    decrypted = root / 'algoss' / dirname / 'test_decrypted' / ('dec%d.wav' % i)
    if(not source.is_file()):
        raise FileNotFoundError(str(source))
    encrypted.parent.mkdir(parents=True, exist_ok=True)
    decrypted.parent.mkdir(parents=True, exist_ok=True)
    decrypted.unlink(missing_ok=True)
    encrypted.with_name('org_' + encrypted.name).unlink(missing_ok=True)
    for res in ('_opus_decoded.wav', '_mp3_decoded.wav', '_opus_raw.wav', '_opus_aligned.wav', '_mp3_raw.wav', '_mp3_aligned.wav'):
        encrypted.with_name(encrypted.stem + res).unlink(missing_ok=True)
    org, enc, dec = map(str, (source, encrypted, decrypted))
    if(alg == '7'):
        fn(org, enc, dec, org_format='wav', new_format=fmt, codec_bitrate=bitrate)
    else:
        codec = 'libopus' if fmt == 'ogg' else 'mp3' if fmt == 'mp3' else None
        fn(org, enc, dec, org_format='wav', new_format=fmt, codec=codec, bitrate=bitrate)


def areMemoryEnough():
    try:
        with open('/proc/meminfo', 'r', encoding='ascii') as f:
            for line in f:
                if(line.startswith('MemAvailable:')):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def runWorker(alg, conn, rootStr, fmt, bitrate):
    root = Path(rootStr)
    sys.path.insert(0, str(root))
    try:
        sys.stdout = open(os.devnull, 'w')
        moduleName, function, _ = ALG[alg]
        module = importlib.import_module(moduleName)
        fn = getattr(module, function)
        conn.send(('ready', None, 0.0, None))
        while True:
            try:
                cmd, fileId = conn.recv()
            except EOFError:
                break
            if(cmd == 'stop'):
                break
            if(cmd != 'run'):
                raise ValueError('unknown command: %r' % (cmd,))
            started = time.monotonic()
            try:
                perfOne(alg, fileId, root, fmt, bitrate, fn)
            except Exception:
                conn.send(('error', fileId, time.monotonic() - started, traceback.format_exc()))
            else:
                conn.send(('ok', fileId, time.monotonic() - started, None))
    except BaseException:
        try:
            conn.send(('fatal', None, 0.0, traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        conn.close()


@dataclass
class ProcessStateDto:
    algo: str
    process: object
    conn: object
    startedAt: float
    processed: int = 0
    ok: int = 0
    ready: bool = False
    closing: bool = False
    errors: int = 0
    inflight: object = None


def getAlg(active, selected, blocked, pending):
    current = Counter(worker.algo for worker in active.values() if(not worker.closing))
    best = None
    bestWeight = -1.0
    for alg in selected:
        if(alg in blocked or len(pending[alg]) <= current[alg] * 2):
            continue
        weight = len(pending[alg]) / (current[alg] + 1)
        if(weight > bestWeight):
            best, bestWeight = alg, weight
    return best


def dispatch(worker, stopping, blocked, pending):
    if(worker.closing or worker.inflight is not None):
        return
    if(stopping or worker.algo in blocked or not pending[worker.algo]):
        try:
            worker.conn.send(('stop', None))
        except (BrokenPipeError, EOFError, OSError):
            pass
        worker.closing = True
        return
    fileId = pending[worker.algo].popleft()
    worker.inflight = fileId
    try:
        worker.conn.send(('run', fileId))
    except (BrokenPipeError, EOFError, OSError):
        pending[worker.algo].appendleft(fileId)
        worker.inflight = None
        worker.closing = True


def retire(worker, active, importErrs, pending, blocked, unexpected=False):
    if(worker.conn not in active):
        return
    del active[worker.conn]
    if(worker.inflight is not None):
        pending[worker.algo].appendleft(worker.inflight)
        unexpected = True
    if(unexpected):
        importErrs[worker.algo] += 1
        print('Worker cocked up on  ALG%s pid=%s crashes=%d' % (worker.algo, worker.process.pid, importErrs[worker.algo]), flush=True)
        if(importErrs[worker.algo] >= 2):
            blocked.add(worker.algo)
            print('blicked ALG%s failed 2 times' % worker.algo, flush=True)
    elif(worker.ready):
        print('process done ALG%s pid=%s processed=%d ok=%d errors=%d' % (worker.algo, worker.process.pid, worker.processed, worker.ok, worker.errors), flush=True)
    worker.conn.close()
    worker.process.join(timeout=0.1)
    if(worker.process.is_alive()):
        worker.process.terminate()
        worker.process.join(timeout=2)
    if(worker.process.is_alive()):
        worker.process.kill()
        worker.process.join(timeout=2)
    worker.process.close()


def run(args):
    root = Path(args.root).resolve()
    selected = args.alg.split(',')
    totalFlesPerAlg = args.end - args.start + 1
    pending = {alg: deque(range(args.start, args.end + 1)) for alg in selected}
    done = Counter()
    cockups = Counter()
    importErrs = Counter()
    totalErrors = 0
    stopping = False
    startTime = time.monotonic()
    nextLaunchTme = startTime
    ctx = mp.get_context('spawn')
    active = {}
    firstLaunch = {}
    lastRam = 0.0
    blocked = set()
    launchGap = 3.0
    progressEvery = 100
    maxErrors = 10

    print('POOL max=%d alg=%s files on alg=%d codec=%s' % (args.threads, ','.join(selected), totalFlesPerAlg, args.codec or 'none'), flush=True)
    try:
        while True:
            if(active):
                readyConnections = wait(list(active), timeout=0.5)
                for conn in readyConnections:
                    worker = active.get(conn)
                    if(worker is None):
                        continue
                    try:
                        status, fileId, took, error = conn.recv()
                    except (EOFError, OSError):
                        retire(worker, active, importErrs, pending, blocked, unexpected=not worker.closing)
                        continue
                    if(status == 'ready'):
                        worker.ready = True
                        dispatch(worker, stopping, blocked, pending)
                    elif(status in ('ok', 'error')):
                        if(worker.inflight != fileId):
                            print('protocol f up ALG%s pid=%s expected=%r got=%r' % (worker.algo, worker.process.pid, worker.inflight, fileId), flush=True)
                            retire(worker, active, importErrs, pending, blocked, unexpected=True)
                            continue
                        worker.inflight = None
                        worker.processed += 1
                        done[worker.algo] += 1
                        if(status == 'ok'):
                            worker.ok += 1
                        else:
                            worker.errors += 1
                            cockups[worker.algo] += 1
                            totalErrors += 1
                            print('err ALG%s pid=%s file=%d\n%s' % (worker.algo, worker.process.pid, fileId, error), file=sys.stderr, flush=True)
                            if(totalErrors >= maxErrors):
                                stopping = True
                                print('ta mach errs %d' % totalErrors, flush=True)
                        if(worker.processed % progressEvery == 0):
                            now = time.monotonic()
                            elapsed = max(now - worker.startedAt, 1e-9)
                            algElapsed = max(now - firstLaunch[worker.algo], 1e-9)
                            algLeft = totalFlesPerAlg - done[worker.algo]
                            algRate = done[worker.algo] / algElapsed
                            ety = algLeft / algRate if algRate > 0 else float('inf')
                            print('upd ALG%s pid=%s worker=%d ok=%d error=%d ALG_total=%d/%d remaining=%d rate=%.3f files pre sec elapsed=%.0fs ALG_ETA~%.0fs' % (worker.algo, worker.process.pid, worker.processed, worker.ok, worker.errors, done[worker.algo], totalFlesPerAlg, algLeft, worker.processed / elapsed, elapsed, ety), flush=True)
                        dispatch(worker, stopping, blocked, pending)
                    elif(status == 'fatal'):
                        print('fatal ALG%s pid=%s:\n%s' % (worker.algo, worker.process.pid, error), file=sys.stderr, flush=True)
                        retire(worker, active, importErrs, pending, blocked, unexpected=True)
                    else:
                        print('somes hit ALG%s: %r' % (worker.algo, status), file=sys.stderr, flush=True)
                        retire(worker, active, importErrs, pending, blocked, unexpected=True)
            else:
                time.sleep(0.15)

            for worker in list(active.values()):
                if(not worker.process.is_alive() and not worker.conn.poll()):
                    retire(worker, active, importErrs, pending, blocked, unexpected=not worker.closing)
            remaining = any(pending[alg] and alg not in blocked for alg in selected)
            if(not active and (not remaining or stopping)):
                break
            now = time.monotonic()
            starting = any(not worker.ready and not worker.closing for worker in active.values())
            if(not stopping and len(active) < args.threads and not starting and now >= nextLaunchTme):
                alg = getAlg(active, selected, blocked, pending)
                if(alg is not None):
                    avail = areMemoryEnough()
                    memoryOk = not active or avail is None or avail >= args.minAvbGb * 1024**3
                    if(memoryOk):
                        parentConn, childConn = ctx.Pipe(duplex=True)
                        proc = ctx.Process(target=runWorker, args=(alg, childConn, str(root), args.codec, args.bitrate), daemon=False)
                        try:
                            proc.start()
                        except BaseException:
                            parentConn.close()
                            childConn.close()
                            raise
                        childConn.close()
                        worker = ProcessStateDto(alg, proc, parentConn, now)
                        active[parentConn] = worker
                        firstLaunch.setdefault(alg, now)
                        nextLaunchTme = now + launchGap
                        print('start ALG%s pid=%s active=%d/%d queued=%d' % (alg, proc.pid, len(active), args.threads, len(pending[alg])), flush=True)
                    elif(now - lastRam >= 10):
                        print('no Ram %.2f GiB avail active=%d new worker delayed' % (avail / 1024**3, len(active)), flush=True)
                        lastRam = now
    except KeyboardInterrupt:
        print('\nstop terminating active workers', flush=True)
        for worker in list(active.values()):
            if(worker.process.is_alive()):
                worker.process.terminate()
        for worker in list(active.values()):
            worker.process.join(timeout=3)
            worker.conn.close()
            if(worker.process.is_alive()):
                worker.process.kill()
                worker.process.join(timeout=1)
            worker.process.close()
        return 130

    unfinished = 0
    for alg in selected:
        missing = totalFlesPerAlg - done[alg]
        unfinished += missing
        print('result ALG%s processed=%d/%d ok=%d errors=%d unprocessed=%d' % (alg, done[alg], totalFlesPerAlg, done[alg] - cockups[alg], cockups[alg], missing), flush=True)
    print('pool closd seconds=%.1f files=%d errors=%d unprocessed=%d' % (time.monotonic() - startTime, sum(done.values()), totalErrors, unfinished), flush=True)
    return 1 if totalErrors or unfinished else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument('--codec', choices=('mp3', 'opus', 'none', 'no'), default='none')
    parser.add_argument('--bitrate', default='96k')
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--end', type=int, default=10)
    parser.add_argument('--alg', default='1,2,3,5,6,7')
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--min-avb-gb', type=float, default=2.5, dest='minAvbGb')
    args = parser.parse_args()
    if(args.start > args.end or args.threads < 1 or args.minAvbGb < 0):
        parser.error('invalid range threads or avg gb')
    if(any(alg not in ALG for alg in args.alg.split(',')) or len(set(args.alg.split(','))) != len(args.alg.split(','))):
        parser.error('invalid alg')
    args.codec = 'ogg' if args.codec == 'opus' else None if args.codec in ('none', 'no') else 'mp3'
    sys.exit(run(args))


if(__name__ == '__main__'):
    main()
