
#!/usr/bin/env python3
"""NearS batch runner: dynamic pool of up to 12 processes.

Each process loads one algorithm and reuses its models.
When its algorithm finishes, it exits and frees memory.
The master assigns the freed slot to an unfinished algorithm.

Examples:
    python3 -m measures.run_nears_12 --codec none --end 200
    python3 -m measures.run_nears_12 --codec mp3 --bitrate 64k --end 1000
    python3 -m measures.run_nears_12 --codec opus --bitrate 96k --end 1000
"""

import os

# Set before importing numerical libraries.
for _name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_name] = "1"

os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["MPLBACKEND"] = "Agg"

import argparse
from collections import Counter, deque
from dataclasses import dataclass
import importlib
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import sys
import time
import traceback


ALGOS = {
    "1": ("algoss.alg1_sim.script1", "test_1_run", "alg1_sim"),
    "2": ("algoss.alg2_wavelet.script_wavelet", "test_2_run", "alg2_wavelet"),
    "3": ("algoss.alg3_lossless.script_lossless", "test_3_run", "alg3_lossless"),
    "5": ("algoss.alg5_emd.emd_v3", "test_5_run", "alg5_emd"),
    "6": ("algoss.alg6_wht.wht_v3", "test_6_run", "alg6_wht"),
    "7": ("algoss.alg7_kra.test_realtime", "test_7_run", "alg7_kra"),
}


def process_one(alg, i, root, fmt, bitrate, fn):
    dirname = ALGOS[alg][2]

    source = (
        root / "dataset" / "test_sounds" /
        ("test_sound%d.wav" % i)
    )

    encrypted = (
        root / "algoss" / dirname /
        "test_encrypted" / ("enc%d.wav" % i)
    )

    decrypted = (
        root / "algoss" / dirname /
        "test_decrypted" / ("dec%d.wav" % i)
    )

    if not source.is_file():
        raise FileNotFoundError(str(source))

    encrypted.parent.mkdir(parents=True, exist_ok=True)
    decrypted.parent.mkdir(parents=True, exist_ok=True)

    decrypted.unlink(missing_ok=True)

    encrypted.with_name(
        "org_" + encrypted.name
    ).unlink(missing_ok=True)

    for suffix in (
        "_opus_decoded.wav",
        "_mp3_decoded.wav",
        "_opus_raw.wav",
        "_opus_aligned.wav",
        "_mp3_raw.wav",
        "_mp3_aligned.wav",
    ):
        encrypted.with_name(
            encrypted.stem + suffix
        ).unlink(missing_ok=True)

    org, enc, dec = map(str, (source, encrypted, decrypted))

    if alg == "6":
        fn(
            org, enc, dec,
            org_format="wav",
            new_format=fmt,
            codec=("libopus" if fmt == "ogg" else "mp3"),
            bitrate=bitrate,
        )

    elif alg == "7":
        fn(
            org, enc, dec,
            org_format="wav",
            new_format=fmt,
            codec_bitrate=bitrate,
        )

    else:
        fn(
            org, enc, dec,
            org_format="wav",
            new_format=fmt,
            codec=("libopus" if fmt == "ogg" else "mp3"),
            bitrate=bitrate,
        )


def available_memory_bytes():
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass

    return None


# ============================================================
# WORKER PROCESS
# ============================================================

def worker_main(alg, conn, root_str, fmt, bitrate):
    """
    One worker loads only one algorithm.

    Tasks arrive dynamically from the master via Pipe.
    Models and imports are reused between files.

    The worker exits when its algorithm has no more tasks.
    """

    root = Path(root_str)
    sys.path.insert(0, str(root))

    try:
        # Hide noisy algorithm stdout.
        # Master receives progress through Pipe.
        sys.stdout = open(os.devnull, "w")

        module_name, function, _ = ALGOS[alg]

        module = importlib.import_module(module_name)
        fn = getattr(module, function)

        conn.send(("ready", None, 0.0, None))

        while True:
            try:
                cmd, file_id = conn.recv()
            except EOFError:
                break

            if cmd == "stop":
                break

            if cmd != "run":
                raise ValueError(
                    "Unknown worker command: %r" % (cmd,)
                )

            started = time.monotonic()

            try:
                process_one(
                    alg,
                    file_id,
                    root,
                    fmt,
                    bitrate,
                    fn,
                )

            except Exception:
                conn.send((
                    "error",
                    file_id,
                    time.monotonic() - started,
                    traceback.format_exc(),
                ))

            else:
                conn.send((
                    "ok",
                    file_id,
                    time.monotonic() - started,
                    None,
                ))

    except BaseException:
        try:
            conn.send((
                "fatal",
                None,
                0.0,
                traceback.format_exc(),
            ))
        except (BrokenPipeError, EOFError, OSError):
            pass

    finally:
        conn.close()


@dataclass
class WorkerState:
    algo: str
    process: object
    conn: object
    started_at: float

    ready: bool = False
    closing: bool = False
    inflight: object = None

    processed: int = 0
    ok: int = 0
    errors: int = 0
    work_seconds: float = 0.0


# ============================================================
# MASTER / DYNAMIC SCHEDULER
# ============================================================

def run_master(args):
    root = Path(args.root).resolve()

    selected = args.algos.split(",")

    if (
        not selected
        or len(selected) != len(set(selected))
        or any(a not in ALGOS for a in selected)
    ):
        raise ValueError(
            "--algos: use distinct algorithm numbers "
            "from 1,2,3,5,6,7"
        )

    if args.start < 1 or args.end < args.start:
        raise ValueError("Invalid --start / --end range")

    if not 1 <= args.max_workers <= 12:
        raise ValueError(
            "--max-workers must be between 1 and 12"
        )

    if args.progress_every < 1 or args.max_errors < 1:
        raise ValueError(
            "--progress-every and --max-errors must be positive"
        )

    if args.launch_gap < 0 or args.min_available_gb < 0:
        raise ValueError(
            "--launch-gap and --min-available-gb cannot be negative"
        )

    total_files_per_algo = args.end - args.start + 1

    # Central task queues.
    # Each algorithm has its own list of unprocessed file IDs.
    pending = {
        alg: deque(range(args.start, args.end + 1))
        for alg in selected
    }

    completed = Counter()
    failed = Counter()

    total_errors = 0

    blocked = set()
    import_failures = Counter()

    first_launch = {}

    started_at = time.monotonic()
    next_launch_at = started_at
    last_ram_notice = 0.0

    stopping = False

    # Master Pipe endpoint -> worker state.
    active = {}

    # Spawn: workers import only the algorithm they need.
    ctx = mp.get_context("spawn")

    print(
        "[POOL] max=%d algos=%s files_per_algo=%d codec=%s" % (
            args.max_workers,
            ",".join(selected),
            total_files_per_algo,
            args.codec or "none",
        ),
        flush=True,
    )

    if args.dry_run:
        for alg in selected:
            print(
                "ALG%s: files %d..%d (%d)" % (
                    alg,
                    args.start,
                    args.end,
                    total_files_per_algo,
                )
            )

        print(
            "Workers are allocated dynamically. "
            "No fixed --workers distribution."
        )

        return 0

    # --------------------------------------------------------
    # Scheduling
    # --------------------------------------------------------

    def counts():
        return Counter(
            w.algo
            for w in active.values()
            if not w.closing
        )

    def pick_algo():
        """
        Select an algorithm for a new worker.

        Prefer algorithms with many unassigned files
        relative to their current worker count.

        At startup, this naturally spreads processes
        across the algorithms.

        After a fast algorithm finishes, its former
        slots become available to unfinished algorithms.
        """

        current = counts()

        options = [
            alg
            for alg in selected
            if (
                alg not in blocked
                and len(pending[alg]) > current[alg] * 2
            )
        ]

        if not options:
            return None

        return max(
            options,
            key=lambda alg: (
                len(pending[alg]) / (current[alg] + 1),
                -selected.index(alg),
            ),
        )

    def dispatch(w):
        """
        Give the next file to an idle worker.

        If no files remain for its algorithm,
        tell the worker to exit.
        """

        if w.closing or w.inflight is not None:
            return

        if (
            stopping
            or w.algo in blocked
            or not pending[w.algo]
        ):
            try:
                w.conn.send(("stop", None))
            except (BrokenPipeError, EOFError, OSError):
                pass

            w.closing = True
            return

        file_id = pending[w.algo].popleft()

        w.inflight = file_id

        try:
            w.conn.send(("run", file_id))

        except (BrokenPipeError, EOFError, OSError):
            pending[w.algo].appendleft(file_id)
            w.inflight = None
            w.closing = True

    def retire(w, unexpected=False):
        """
        Remove a completed/dead worker.

        If it crashed while processing a file,
        return that file to the queue.
        """

        if w.conn not in active:
            return

        del active[w.conn]

        if w.inflight is not None:
            pending[w.algo].appendleft(w.inflight)
            unexpected = True

        if unexpected:
            import_failures[w.algo] += 1

            print(
                "[WORKER LOST] ALG%s pid=%s crashes=%d" % (
                    w.algo,
                    w.process.pid,
                    import_failures[w.algo],
                ),
                flush=True,
            )

            # Prevent endless respawns if the algorithm
            # cannot even start.
            if import_failures[w.algo] >= 2:
                blocked.add(w.algo)

                print(
                    "[BLOCKED] ALG%s failed twice; "
                    "remaining files will not be started" % (
                        w.algo
                    ),
                    flush=True,
                )

        elif w.ready:
            print(
                "[WORKER DONE] ALG%s pid=%s "
                "processed=%d ok=%d errors=%d" % (
                    w.algo,
                    w.process.pid,
                    w.processed,
                    w.ok,
                    w.errors,
                ),
                flush=True,
            )

        w.conn.close()

        w.process.join(timeout=0.1)

        if w.process.is_alive():
            w.process.terminate()
            w.process.join(timeout=2)

        if w.process.is_alive():
            w.process.kill()
            w.process.join(timeout=2)

        w.process.close()

    # --------------------------------------------------------
    # Main scheduler loop
    # --------------------------------------------------------

    try:
        while True:

            # Check messages from running workers.
            if active:
                ready_connections = wait(
                    list(active),
                    timeout=0.5,
                )

                for conn in ready_connections:
                    w = active.get(conn)

                    if w is None:
                        continue

                    try:
                        status, file_id, took, error = conn.recv()

                    except (EOFError, OSError):
                        retire(
                            w,
                            unexpected=not w.closing,
                        )
                        continue

                    # Worker finished importing its algorithm.
                    if status == "ready":
                        w.ready = True
                        dispatch(w)

                    # Worker finished one audio file.
                    elif status in ("ok", "error"):

                        if w.inflight != file_id:
                            print(
                                "[PROTOCOL ERROR] ALG%s pid=%s "
                                "expected=%r got=%r" % (
                                    w.algo,
                                    w.process.pid,
                                    w.inflight,
                                    file_id,
                                ),
                                flush=True,
                            )

                            retire(w, unexpected=True)
                            continue

                        w.inflight = None

                        w.processed += 1
                        w.work_seconds += took

                        completed[w.algo] += 1

                        if status == "ok":
                            w.ok += 1

                        else:
                            w.errors += 1
                            failed[w.algo] += 1
                            total_errors += 1

                            print(
                                "[ERROR] ALG%s pid=%s file=%d\n%s" % (
                                    w.algo,
                                    w.process.pid,
                                    file_id,
                                    error,
                                ),
                                file=sys.stderr,
                                flush=True,
                            )

                            if total_errors >= args.max_errors:
                                stopping = True

                                print(
                                    "[STOP] %d errors reached "
                                    "--max-errors" % total_errors,
                                    flush=True,
                                )

                        # Per-worker progress every N files.
                        if w.processed % args.progress_every == 0:

                            now = time.monotonic()

                            elapsed = max(
                                now - w.started_at,
                                1e-9,
                            )

                            alg_elapsed = max(
                                now - first_launch[w.algo],
                                1e-9,
                            )

                            alg_left = (
                                total_files_per_algo -
                                completed[w.algo]
                            )

                            alg_rate = (
                                completed[w.algo] / alg_elapsed
                            )

                            eta = (
                                alg_left / alg_rate
                                if alg_rate > 0
                                else float("inf")
                            )

                            print(
                                "[PROGRESS] ALG%s pid=%s "
                                "worker=%d ok=%d error=%d "
                                "ALG_total=%d/%d remaining=%d "
                                "rate=%.3f files/s "
                                "elapsed=%.0fs ALG_ETA~%.0fs" % (
                                    w.algo,
                                    w.process.pid,
                                    w.processed,
                                    w.ok,
                                    w.errors,
                                    completed[w.algo],
                                    total_files_per_algo,
                                    alg_left,
                                    w.processed / elapsed,
                                    elapsed,
                                    eta,
                                ),
                                flush=True,
                            )

                        # Give this process another file immediately.
                        dispatch(w)

                    # Algorithm failed during loading or startup.
                    elif status == "fatal":

                        print(
                            "[FATAL] ALG%s pid=%s:\n%s" % (
                                w.algo,
                                w.process.pid,
                                error,
                            ),
                            file=sys.stderr,
                            flush=True,
                        )

                        retire(w, unexpected=True)

                    else:
                        print(
                            "[BAD MESSAGE] ALG%s: %r" % (
                                w.algo,
                                status,
                            ),
                            file=sys.stderr,
                            flush=True,
                        )

                        retire(w, unexpected=True)

            else:
                time.sleep(0.15)

            # Recover from workers that died unexpectedly.
            for w in list(active.values()):

                if (
                    not w.process.is_alive()
                    and not w.conn.poll()
                ):
                    retire(
                        w,
                        unexpected=not w.closing,
                    )

            # Check if anything remains.
            remaining = any(
                pending[a] and a not in blocked
                for a in selected
            )

            if not active and (not remaining or stopping):
                break

            now = time.monotonic()

            # Only one process may be importing its algorithm
            # at a time. This reduces startup RAM spikes.
            starting = any(
                not w.ready and not w.closing
                for w in active.values()
            )

            # Start a new worker if a global slot is free.
            if (
                not stopping
                and len(active) < args.max_workers
                and not starting
                and now >= next_launch_at
            ):

                alg = pick_algo()

                if alg is not None:
                    avail = available_memory_bytes()

                    memory_ok = (
                        not active
                        or avail is None
                        or avail >= args.min_available_gb * 1024**3
                    )

                    if memory_ok:

                        parent_conn, child_conn = ctx.Pipe(
                            duplex=True
                        )

                        process = ctx.Process(
                            target=worker_main,
                            args=(
                                alg,
                                child_conn,
                                str(root),
                                args.codec,
                                args.bitrate,
                            ),
                            daemon=False,
                        )

                        try:
                            process.start()

                        except BaseException:
                            parent_conn.close()
                            child_conn.close()
                            raise

                        child_conn.close()

                        w = WorkerState(
                            alg,
                            process,
                            parent_conn,
                            now,
                        )

                        active[parent_conn] = w

                        first_launch.setdefault(alg, now)

                        next_launch_at = (
                            now + args.launch_gap
                        )

                        print(
                            "[START] ALG%s pid=%s "
                            "active=%d/%d queued=%d" % (
                                alg,
                                process.pid,
                                len(active),
                                args.max_workers,
                                len(pending[alg]),
                            ),
                            flush=True,
                        )

                    elif now - last_ram_notice >= 10:

                        print(
                            "[RAM GUARD] %.2f GiB available "
                            "active=%d; new worker delayed" % (
                                avail / 1024**3,
                                len(active),
                            ),
                            flush=True,
                        )

                        last_ram_notice = now

    except KeyboardInterrupt:

        print(
            "\n[STOP] terminating active workers",
            flush=True,
        )

        for w in list(active.values()):
            if w.process.is_alive():
                w.process.terminate()

        for w in list(active.values()):
            w.process.join(timeout=3)
            w.conn.close()

            if w.process.is_alive():
                w.process.kill()
                w.process.join(timeout=1)

            w.process.close()

        return 130

    # --------------------------------------------------------
    # Final statistics
    # --------------------------------------------------------

    unfinished = 0

    for alg in selected:

        missing = (
            total_files_per_algo -
            completed[alg]
        )

        unfinished += missing

        print(
            "[RESULT] ALG%s processed=%d/%d "
            "ok=%d errors=%d unprocessed=%d" % (
                alg,
                completed[alg],
                total_files_per_algo,
                completed[alg] - failed[alg],
                failed[alg],
                missing,
            ),
            flush=True,
        )

    print(
        "[POOL DONE] seconds=%.1f "
        "files=%d errors=%d unprocessed=%d" % (
            time.monotonic() - started_at,
            sum(completed.values()),
            total_errors,
            unfinished,
        ),
        flush=True,
    )

    return 1 if total_errors or unfinished else 0


def main():
    parser = argparse.ArgumentParser(
        description=(
            "NearS dynamic process pool: "
            "up to 12 workers"
        )
    )

    parser.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parent),
    )

    parser.add_argument(
        "--codec",
        choices=("mp3", "opus", "ogg", "none"),
        default="mp3",
    )

    parser.add_argument(
        "--bitrate",
        default="64k",
    )

    parser.add_argument(
        "--start",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--end",
        type=int,
        default=19,
    )

    parser.add_argument(
        "--algos",
        default="1,2,3,5,6,7",
        help=(
            "Algorithms to run, e.g. 1,5,7. "
            "Default: all six"
        ),
    )

    parser.add_argument(
        "--max-workers",
        type=int,
        default=12,
        help="Global worker limit, 1..12",
    )

    parser.add_argument(
        "--min-available-gb",
        type=float,
        default=2.5,
    )

    parser.add_argument(
        "--launch-gap",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--max-errors",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    args.codec = (
        "ogg"
        if args.codec in ("opus", "ogg")
        else None
        if args.codec == "none"
        else "mp3"
    )

    sys.exit(run_master(args))


if __name__ == "__main__":
    main()
