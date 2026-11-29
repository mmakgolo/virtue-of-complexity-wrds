"""Run, resume, and read the paired 10,000-draw WRDS replication."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
TARGET = 10_000
BLOCK = 32
WINDOWS = (12, 60, 120)
SAMPLES = ("original", "post")
STATS = ("beta_norm2", "r2", "mean", "vol", "sr", "alpha", "ir", "t_alpha")
WORK = ROOT / ".kmz_run"
STATE_FORMAT = "paired-curves-8-statistics-v1"


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def replace_file(source, destination):
    # Briefly open readers and OneDrive can hold a Windows sharing lock.
    for attempt in range(10):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.1*(attempt+1))


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(value, tmp, indent=1, ensure_ascii=False)
        tmp.flush()
        os.fsync(tmp.fileno())
        temporary = Path(tmp.name)
    try:
        replace_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_run(refresh_wrds=False):
    import kmz_data
    import kmz_numeric
    months, X, y, names = kmz_data.load_inputs(refresh_wrds=refresh_wrds)
    months = pd.PeriodIndex(months, freq="M")
    X, y = np.ascontiguousarray(X, dtype=float), np.ascontiguousarray(y, dtype=float)
    assert months.equals(pd.period_range("1930-01", "2025-12", freq="M"))
    assert X.shape == (len(months), 15) and y.shape == (len(months),)
    assert np.isfinite(X).all() and np.isfinite(y).all() and len(names) == 15
    digest = hashlib.sha256(STATE_FORMAT.encode())
    for array in (months.asi8, X, y):
        digest.update(array.tobytes())
    digest.update("|".join(names).encode())
    digest.update(Path(kmz_numeric.__file__).read_bytes())
    import scipy
    digest.update(f"{np.__version__}|{scipy.__version__}".encode())
    return (months, X, y, list(names)), WORK / digest.hexdigest()[:24]


def block_path(directory, seed):
    return directory / f"block_{(seed-1)//BLOCK:04d}.npz"


def read_block(path):
    with np.load(path, allow_pickle=False) as archive:
        stored = archive["seeds"]
        if stored.ndim != 1 or not np.issubdtype(stored.dtype, np.integer):
            raise ValueError(f"Invalid seed array in {path}")
        ids = stored.tolist()
        totals = {key: archive[key] for key in archive.files if key != "seeds"}
    if not ids or len(set(ids)) != len(ids) or min(ids)<1 or max(ids)>TARGET:
        raise ValueError(f"Invalid draw identifiers in {path}")
    if any(block_path(path.parent, i) != path for i in ids):
        raise ValueError(f"Draw stored in incorrect block in {path}")
    return ids, totals


def expected_shapes(n, d):
    from kmz_numeric import feature_grid
    shapes = {"drop": (d, n-12)}
    for T in WINDOWS:
        shapes[f"pred_{T}"] = (n-T,)
        shapes[f"curve_{T}"] = (2, len(feature_grid(T)), 7, len(STATS))
    return shapes


def seed_digest(ids):
    return hashlib.sha256(np.asarray(sorted(ids), dtype="<i4").tobytes()).hexdigest()


def verify_blocks(data, directory, count):
    """Validate every paired exhibit aggregate and the exact consecutive seed set."""
    months, _, _, names = data
    shapes = expected_shapes(len(months), len(names))
    ids = set()
    for path in sorted(directory.glob("block_*.npz")):
        block_ids, totals = read_block(path)
        if ids.intersection(block_ids):
            raise ValueError(f"Duplicate checkpoint draws in {path.name}")
        ids.update(block_ids)
        if totals.keys() != shapes.keys() or any(
                array.shape != shapes[key] or not np.isfinite(array).all()
                for key, array in totals.items()):
            raise ValueError(f"Incomplete exhibit statistics in {path.name}")
    if ids != set(range(1, count + 1)):
        raise ValueError(f"Checkpoint seeds must cover exactly 1 through {count:,}")
    return seed_digest(ids)


def accepted_final(directory):
    path = directory / "accepted_final.json"
    if not path.exists():
        return None
    cutoff = json.loads(path.read_bytes())
    count = cutoff["final_draws"]
    if (cutoff["input_id"] != directory.name or cutoff["original_target"] != TARGET
            or cutoff["final_status"] != "user_cutoff" or type(count) != int
            or not 1 <= count < TARGET or cutoff["seed_sha256"] != seed_digest(range(1, count+1))):
        raise ValueError("Invalid accepted-final checkpoint receipt")
    return cutoff


def save_draw(directory, seed, result, shapes):
    """Only the process holding the run lock writes. Publish an entire matched draw atomically."""
    if set(result) != set(shapes):
        raise ValueError("Incomplete draw result.")
    for key, array in result.items():
        if array.shape != shapes[key] or not np.isfinite(array).all():
            raise ValueError(f"Draw {seed} has invalid {key}.")
    path = block_path(directory, seed)
    ids, totals = read_block(path) if path.is_file() else ([], {})
    if seed in ids:
        return
    for key, array in result.items():
        if key in totals:
            totals[key] += array
        else:
            totals[key] = np.asarray(array, dtype=float)
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as tmp:
        temporary = Path(tmp.name)
        np.savez(tmp, seeds=np.asarray(sorted(ids+[seed]), dtype="i4"), **totals)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        replace_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def collect(directory):
    ids, totals = set(), {}
    for path in sorted(directory.glob("block_*.npz")):
        block_ids, values = read_block(path)
        if ids.intersection(block_ids):
            raise ValueError("Duplicate random draw in checkpoints.")
        ids.update(block_ids)
        for name, value in values.items():
            if name in totals:
                totals[name] += value
            else:
                totals[name] = value
    if ids:
        for value in totals.values():
            value /= len(ids)
    return ids, totals


def report_inputs(data, directory):
    from kmz_numeric import feature_grid, linear_forecasts
    from threadpoolctl import threadpool_limits
    months, X, y, names = data
    ids, averaged = collect(directory)
    cutoff = accepted_final(directory)
    if cutoff and (len(ids) != cutoff["final_draws"] or seed_digest(ids) != cutoff["seed_sha256"]):
        raise ValueError("Saved draws differ from the accepted final checkpoint")
    forecasts, frames = {}, []
    with threadpool_limits(limits=1):
        for T in WINDOWS:
            linear = linear_forecasts(X, y, T)
            forecasts[T, "Linear ridgeless"] = linear[:, 0]
            forecasts[T, "Linear ridge"] = linear[:, 1]
            if ids:
                forecasts[T, "Nonlinear ridge"] = averaged[f"pred_{T}"]
                index = pd.MultiIndex.from_product(
                    [SAMPLES, feature_grid(T), 10.**np.arange(-3,4)], names=["sample", "P", "z"])
                frame = pd.DataFrame(averaged[f"curve_{T}"].reshape(-1,len(STATS)),
                                     index=index, columns=STATS).reset_index()
                frames.append(frame.assign(T=T))
    curves = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["sample", "T", "P", "z", *STATS])
    drops = dict(zip(names, averaged["drop"])) if ids else {}
    return dict(months=months, y=y, feature_names=names, forecasts=forecasts,
                curves=curves, drop_forecasts=drops, draws=len(ids), vi_draws=len(ids),
                target_draws=TARGET, accepted_draws=cutoff["final_draws"] if cutoff else None,
                holdout=("2024-01","2025-12"))


@contextmanager
def run_lock(directory):
    """The OS releases the lock on process exit, including an interrupted run."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "coordinator.lock").open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("A coordinator is already working on these inputs.") from exc
        yield


def init_worker(X, y, months, backend="cpu"):
    global _evaluate_seed, _limits
    from threadpoolctl import threadpool_limits
    import kmz_numeric  # Load the SciPy BLAS libraries before applying thread limits.
    _limits = threadpool_limits(limits=1)
    if backend == "arc":
        from multiprocessing.util import Finalize
        from kmz_accel.engine import HybridDraw
        _evaluate_seed = HybridDraw(X, y, months)
        Finalize(None, _evaluate_seed.close, exitpriority=10)
    else:
        _evaluate_seed = partial(kmz_numeric.evaluate_draw, X, y, months)


def compute_seed(seed):
    return _evaluate_seed(seed)


def record_backend(directory, ids, backend):
    """Record exact seed boundaries on a backend change without altering saved numeric blocks."""
    path = directory / "execution_backends.json"
    if backend == "cpu" and not path.exists():
        return
    history = json.loads(path.read_bytes()) if path.exists() else {
        "input_id": directory.name, "initial_backend": "cpu", "transitions": []}
    if history["input_id"] != directory.name:
        raise ValueError("Backend provenance belongs to different inputs.")
    implementation = backend
    if backend == "arc":
        from kmz_accel.engine import implementation_id
        implementation = implementation_id()
    transitions = history["transitions"]
    if transitions and transitions[-1]["implementation"] == implementation:
        return
    # Only the process holding the coordinator lock can add seeds between these snapshots.
    ranges = []
    for seed in sorted(ids):
        if ranges and ranges[-1][1] + 1 == seed:
            ranges[-1][1] = seed
        else:
            ranges.append([seed, seed])
    transitions.append(dict(started_utc=utc_now(), backend=backend, implementation=implementation,
                            completed_before_start=ranges))
    atomic_json(path, history)


def run_status(folder):
    path = folder / "status.json"
    cutoff = accepted_final(folder)
    if cutoff:
        state = json.loads(path.read_bytes()) if path.exists() else {}
        published = state.get("state") == "final_at_user_cutoff" and all(
            state.get(key) == value for key, value in cutoff.items())
        return {**cutoff, "completed":cutoff["final_draws"], "target":TARGET,
                "state":"final_at_user_cutoff" if published else "finalization_pending",
                "updated_utc":state.get("updated_utc")}
    if not path.exists():
        return {"state":"not started","completed":0,"target":TARGET}
    state = json.loads(path.read_text(encoding="utf-8"))
    if state["state"] == "running":
        try:
            with run_lock(folder):
                state["state"] = "interrupted; resumable"
        except RuntimeError:
            pass
    return state


def accept_current(count, expected_seed_sha256):
    """Seal this run before rebuilding outputs. Retrying an interrupted publication is safe."""
    from kmz_notebook import refresh_notebook
    from kmz_verify import verify_final
    if not 1 <= count < TARGET:
        raise ValueError(f"The accepted early cutoff must be between 1 and {TARGET-1:,}")
    data, directory = load_run()
    with run_lock(directory):
        digest = verify_blocks(data, directory, count)
        if digest != expected_seed_sha256:
            raise ValueError("Checkpoint seed digest differs from the requested cutoff")
        cutoff = accepted_final(directory)
        if cutoff and (cutoff["final_draws"] != count or cutoff["seed_sha256"] != digest):
            raise ValueError("A different final checkpoint has already been accepted")
        if cutoff is None:
            cutoff = dict(input_id=directory.name, original_target=TARGET, final_draws=count,
                          final_status="user_cutoff", seed_sha256=digest, accepted_utc=utc_now())
            atomic_json(directory / "accepted_final.json", cutoff)
        refresh_notebook(data, directory)
        atomic_json(directory / "status.json", dict(**cutoff, state="final_at_user_cutoff",
                   completed=count, target=TARGET, updated_utc=utc_now()))
        return verify_final()


def run(workers=5, refresh_wrds=False, refresh_every=50, backend=None, draw_limit=TARGET):
    if workers < 1 or refresh_every < 1:
        raise ValueError("Worker and refresh counts must be positive.")
    if not 1 <= draw_limit <= TARGET:
        raise ValueError(f"The draw limit must be between 1 and {TARGET:,}")
    os.chdir(ROOT)
    os.environ.setdefault("MPLBACKEND", "Agg")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    data, directory = load_run(refresh_wrds)
    months, X, y, names = data
    directory.mkdir(parents=True, exist_ok=True)
    status_path = directory / "status.json"
    with run_lock(directory):
        if accepted_final(directory):
            print(json.dumps(run_status(directory), indent=2), flush=True)
            return
        ids, _ = collect(directory)
        if ids and max(ids) > draw_limit:
            raise ValueError("The existing checkpoint contains seeds beyond the requested draw limit")
        provenance = directory / "execution_backends.json"
        if backend is None:
            backend = (json.loads(provenance.read_bytes())["transitions"][-1]["backend"]
                       if provenance.exists() else "cpu")
        if backend not in ("cpu", "arc"):
            raise ValueError(f"Unknown compute backend: {backend}")
        record_backend(directory, ids, backend)
        seeds = iter(i for i in range(1, draw_limit+1) if i not in ids)
        shapes = expected_shapes(len(months),len(names))
        started = time.monotonic()
        previous = len(ids)
        def update_status(state, error=None):
            delta = len(ids)-previous
            elapsed = time.monotonic()-started
            status = dict(state=state, completed=len(ids), target=TARGET, workers=workers, backend=backend,
                          updated_utc=utc_now(), coordinator_pid=os.getpid(),
                          draw_limit=draw_limit,
                          remaining_hours_estimate=(draw_limit-len(ids))*elapsed/(3600*delta) if delta else None)
            if error:
                status["error"] = str(error)
            atomic_json(status_path, status)
        def preserve_requested_report():
            request = WORK / "prelim_report" / f"boundary_{len(ids)}.request.json"
            if request.is_file():
                try:
                    from kmz_capture import preserve_request
                    preserve_request(directory, len(ids), request)
                except (OSError, ValueError) as exc:
                    print(f"Report boundary backup deferred: {exc}",flush=True)
        def refresh():
            from kmz_notebook import refresh_notebook
            preserve_requested_report()
            refresh_notebook(data, directory)
        def interim_refresh():
            try:
                refresh()
            except Exception as exc:
                print(f"Notebook refresh deferred: {type(exc).__name__}: {exc}", flush=True)
        update_status("running")
        print(f"{utc_now()} · {len(ids):,}/{TARGET:,} complete · {workers} workers · {directory.name}",flush=True)
        try:
            # A restart can land at the reporting milestone before its notebook was rendered.
            preserve_requested_report()
            with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                                     initargs=(X, y, months, backend)) as pool:
                pending = {}
                def submit():
                    seed = next(seeds, None)
                    if seed is not None:
                        pending[pool.submit(compute_seed,seed)] = seed
                for _ in range(workers):
                    submit()
                while pending:
                    ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for job in ready:
                        seed = pending.pop(job)
                        save_draw(directory, seed, job.result(), shapes)
                        ids.add(seed)
                        submit()
                        update_status("running")
                        print(f"{utc_now()} · {len(ids):,}/{TARGET:,} · draw {seed}",flush=True)
                        if len(ids) in (1,5,10) or len(ids)%refresh_every==0 and len(ids)<TARGET:
                            interim_refresh()
            if ids != set(range(1, draw_limit+1)):
                raise ValueError("The requested seed prefix is incomplete")
            refresh()
            update_status("complete" if draw_limit == TARGET else "draw_limit_reached")
        except BaseException as exc:
            update_status("stopped", error=str(exc) or type(exc).__name__)
            raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--backend", choices=("cpu", "arc"),
                     help="float64 CPU or hybrid Intel Arc/CPU; resumes the last backend by default")
    cli.add_argument("--refresh-wrds", action="store_true")
    cli.add_argument("--refresh-every", type=int, default=50)
    cli.add_argument("--draw-limit", type=int, default=TARGET,
                     help="run only seeds 1 through this limit within the original 10,000 budget")
    cli.add_argument("--status", action="store_true")
    cli.add_argument("--refresh-notebook", action="store_true")
    cli.add_argument("--accept-current", type=int, metavar="COUNT",
                     help="seal a verified saved prefix as final and rebuild the notebook")
    cli.add_argument("--expected-seed-sha256", help="SHA-256 of sorted little-endian int32 seed IDs")
    args = cli.parse_args()
    if (args.accept_current is None) != (args.expected_seed_sha256 is None):
        cli.error("--accept-current and --expected-seed-sha256 must be supplied together")
    if args.accept_current is not None:
        result = accept_current(args.accept_current, args.expected_seed_sha256)
        print(f"Verified and sealed {result['draw_count']:,} draws from a planned {TARGET:,}.")
    elif args.status or args.refresh_notebook:
        data, folder = load_run(args.refresh_wrds)
        if args.refresh_notebook:
            from kmz_notebook import refresh_notebook
            refresh_notebook(data, folder)
        if args.status:
            print(json.dumps(run_status(folder), indent=2))
    else:
        run(args.workers, args.refresh_wrds, args.refresh_every, args.backend, args.draw_limit)
