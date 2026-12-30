"""Resumable execution of a battery.

A battery is a list of jobs.  A job is a dict with a unique ``job`` key and is
executed by a module-level worker that returns a list of flat result rows.

* ``rows.jsonl``  -- one line per result row, tagged with its job key;
* ``jobs.jsonl``  -- one line per finished job: status, elapsed time, error text;
* ``run_info.json`` -- configuration hash, planned/finished counts, environment.

Restarting skips jobs already recorded as ``ok``.  Rows of a job that has no
``ok`` record (for example after an interruption) are ignored by ``load_rows``.
Errors are recorded and counted, never dropped.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "05_runs"
CONFIGS = ROOT / "03_configs"


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def load_config(battery: str) -> dict[str, Any]:
    return json.loads((CONFIGS / f"{battery}.json").read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_hashes() -> dict[str, str]:
    """Hash of every engine, battery and published module, taken when a call starts."""
    base = ROOT / "02_code"
    paths = sorted([*base.glob("uavsched/*.py"), *base.glob("batteries/*.py"), *base.glob("legacy/*.py")])
    return {p.relative_to(base).as_posix(): file_sha256(p)[:16] for p in paths}


def _single_threaded_children() -> None:
    """Set in the parent, because a child loads NumPy (and its thread buffers) before any initializer runs."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ.setdefault(name, "1")


def normal_scheduling(pid: int | None = None) -> bool:
    """Leave the power-saving class that Windows 11 gives to processes without a window.

    In that class every worker shares the efficiency cores (measured here: 8 logical processors at 100%, the other
    8 idle, 40% of a core per worker).  Only run times change.  Returns True when the request was accepted."""
    if os.name != "nt":
        return False
    import ctypes

    class State(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x0200, False, pid or os.getpid())  # PROCESS_SET_INFORMATION
    if not handle:
        return False
    try:
        state = State(1, 1, 0)  # execution-speed throttling: controlled by us, off
        return bool(kernel.SetProcessInformation(ctypes.c_void_p(handle), 4, ctypes.byref(state), ctypes.sizeof(state)))
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


def _guarded(worker: Callable[[dict], list[dict]], job: dict) -> tuple[str, str, float, list[dict], str]:
    t0 = time.perf_counter()
    try:
        return job["job"], "ok", time.perf_counter() - t0, [jsonable(r) for r in worker(job)], ""
    except Exception:
        return job["job"], "error", time.perf_counter() - t0, [], traceback.format_exc()


def _timed(worker, job):
    t0 = time.perf_counter()
    key, status, _, rows, error = _guarded(worker, job)
    return key, status, time.perf_counter() - t0, rows, error


def _records(path: Path):
    """Complete JSON lines of a journal.  A line cut by an interruption is skipped, so its job counts as not done."""
    if not path.exists():
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def finished_jobs(folder: Path) -> dict[str, str]:
    return {record["job"]: record["status"] for record in _records(folder / "jobs.jsonl")}


def run_jobs(battery: str, jobs: list[dict], worker: Callable[[dict], list[dict]], workers: int = 8,
             config: dict | None = None, folder: Path | None = None, budget_s: float | None = None) -> dict[str, Any]:
    """Execute pending jobs.  ``budget_s`` stops submitting new work after that
    many seconds (the battery then resumes on the next call)."""
    folder = folder or RUNS / battery
    folder.mkdir(parents=True, exist_ok=True)
    keys = [j["job"] for j in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError("job keys must be unique")
    done = {k for k, s in finished_jobs(folder).items() if s == "ok"}
    pending = [j for j in jobs if j["job"] not in done]
    start = time.time()
    hashes = code_hashes()
    counts = {"ok": 0, "error": 0}

    def record(result, rows_file, jobs_file):
        key, status, elapsed, rows, error = result
        for row in rows:
            rows_file.write(json.dumps({"job": key, **row}, allow_nan=False) + "\n")
        rows_file.flush()
        entry = {"job": key, "status": status, "elapsed_s": round(elapsed, 6), "rows": len(rows)}
        if error:
            entry["error"] = error
        jobs_file.write(json.dumps(entry) + "\n")
        jobs_file.flush()
        counts[status] += 1

    for name in ("rows.jsonl", "jobs.jsonl"):
        path = folder / name
        if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
            with open(path, "a", encoding="utf-8") as fh:
                fh.write("\n")  # an interruption may have cut the last line
    with open(folder / "rows.jsonl", "a", encoding="utf-8") as rows_file, open(folder / "jobs.jsonl", "a", encoding="utf-8") as jobs_file:
        if workers <= 1:
            normal_scheduling()
            for job in pending:
                if budget_s is not None and time.time() - start > budget_s:
                    break
                record(_timed(worker, job), rows_file, jobs_file)
        elif pending:
            _single_threaded_children()
            with ProcessPoolExecutor(max_workers=workers, initializer=normal_scheduling) as pool:
                queue = iter(pending)
                live = set()
                exhausted = False
                while True:
                    while not exhausted and len(live) < 3 * workers:
                        if budget_s is not None and time.time() - start > budget_s:
                            exhausted = True
                            break
                        job = next(queue, None)
                        if job is None:
                            exhausted = True
                            break
                        live.add(pool.submit(_timed, worker, job))
                    if not live:
                        break
                    finished = next(as_completed(live))
                    live.discard(finished)
                    record(finished.result(), rows_file, jobs_file)
    status = finished_jobs(folder)
    info = {
        "battery": battery, "planned_jobs": len(jobs), "ok_jobs": sum(status.get(k) == "ok" for k in keys),
        "error_jobs": sum(status.get(k) == "error" for k in keys), "workers": workers,
        "last_call_s": round(time.time() - start, 2), "last_call_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code": hashes,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest() if config else None,
        "python": sys.version.split()[0], "platform": platform.platform(),
    }
    history = folder / "run_history.jsonl"
    with open(history, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info) + "\n")
    (folder / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[{battery}] planned {len(jobs)} | done now {counts['ok']} | errors now {counts['error']} | "
          f"total ok {info['ok_jobs']} | {info['last_call_s']} s", flush=True)
    return info


def load_rows(battery: str, folder: Path | None = None):
    """Rows of the last completed execution of every job, as a DataFrame.

    ``jobs.jsonl`` stores how many rows each execution wrote, so rows left behind by an
    interrupted or repeated execution are never mixed with those of the last one.
    """
    import pandas as pd

    folder = folder or RUNS / battery
    expected: dict[str, int] = {}
    for record in _records(folder / "jobs.jsonl"):
        expected.pop(record["job"], None)
        if record["status"] == "ok":
            expected[record["job"]] = record["rows"]
    rows: dict[str, list[dict]] = {}
    for row in _records(folder / "rows.jsonl"):  # the count below catches any real loss
        if row["job"] in expected:
            rows.setdefault(row["job"], []).append(row)
    out = []
    for key, group in rows.items():
        out.extend(group[len(group) - expected[key]:] if expected[key] else [])
    short = [k for k, n in expected.items() if len(rows.get(k, [])) < n]
    if short:
        raise ValueError(f"{battery}: {len(short)} completed jobs have missing rows, e.g. {short[0]}")
    return pd.DataFrame(out)
