"""Google Cluster Data 2011 (clusterdata-2011-2): windows and task attributes.

Reads the first 12 of 500 ``task_events`` shards (about the first 16.9 h of the
trace), rebuilds one record per task and applies a window-selection rule that
uses arrivals only, before any scheduler is run.

What the trace provides here: submission time, requested CPU, priority and
scheduling class.  Requests are normalised by the largest machine (documentation,
"Normalization").  The observed run time depends on Google's own scheduler, so it is
summarised for context and is *not* used as intrinsic work.

Usage: python -m datasets.google2011
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "04_data" / "raw" / "google2011" / "task_events"
OUT = ROOT / "04_data" / "processed" / "google2011"
COLUMNS = ["time", "missing", "job", "index", "machine", "event", "user", "sched_class", "priority", "cpu", "ram", "disk", "different"]
EVENTS = {0: "SUBMIT", 1: "SCHEDULE", 2: "EVICT", 3: "FAIL", 4: "FINISH", 5: "KILL", 6: "LOST", 7: "UPDATE_PENDING", 8: "UPDATE_RUNNING"}
TRACE_START_US = 600_000_000      # events at t=0 predate the trace; the clock starts at 600 s
WINDOW_S, BIN_S = 3600, 60
PRODUCTION = 9                    # lowest priority of the production band (Reiss et al., SoCC 2012)


def load() -> pd.DataFrame:
    parts = []
    for path in sorted(RAW.glob("part-*.csv.gz")):
        with gzip.open(path, "rt") as fh:
            parts.append(pd.read_csv(fh, header=None, names=COLUMNS, usecols=[0, 1, 2, 3, 5, 7, 8, 9, 10],
                                     dtype={"time": "uint64", "job": "int64", "index": "int64"}))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ev = load()
    audit = {"rows": int(len(ev)), "events": {EVENTS[int(k)]: int(v) for k, v in ev.event.value_counts().sort_index().items()},
             "rows_with_missing_info": {str(k): int(v) for k, v in ev.missing.value_counts().items()},
             "duplicate_rows": int(ev.duplicated().sum()), "last_event_s": float(ev.time.max() / 1e6)}
    ev = ev.drop_duplicates()
    ev = ev.sort_values(["time"], kind="stable")
    keys = ["job", "index"]
    submits = ev[ev.event == 0]
    first = submits.groupby(keys, sort=False).agg(submit_us=("time", "first"), n_submits=("time", "size"), sched_class=("sched_class", "first"),
                                                 priority=("priority", "first"), cpu=("cpu", "first"), ram=("ram", "first"))
    start = ev[ev.event == 1].groupby(keys, sort=False).time.first().rename("first_schedule_us")
    terminal = ev[ev.event.isin([2, 3, 4, 5, 6])]
    last = terminal.groupby(keys, sort=False).agg(last_end_us=("time", "last"), last_end_event=("event", "last"), n_ends=("time", "size"))
    evicted = ev[ev.event == 2].groupby(keys, sort=False).size().rename("n_evictions")
    tasks = first.join(start).join(last).join(evicted).reset_index()
    tasks["n_evictions"] = tasks.n_evictions.fillna(0).astype(int)
    pre = tasks.submit_us < TRACE_START_US
    audit.update(
        distinct_tasks_with_submit=int(len(tasks)), submitted_before_trace_start=int(pre.sum()),
        tasks_resubmitted=int((tasks.n_submits > 1).sum()), tasks_evicted_at_least_once=int((tasks.n_evictions > 0).sum()),
        tasks_without_terminal_event_in_shards=int(tasks.last_end_us.isna().sum()),
        tasks_without_cpu_request=int(tasks.cpu.isna().sum()), tasks_with_zero_cpu_request=int((tasks.cpu == 0).sum()),
        tasks_seen_only_through_other_events=int(ev.groupby(keys).ngroups - len(tasks)))
    tasks = tasks[~pre].copy()
    tasks["submit_s"] = (tasks.submit_us - TRACE_START_US) / 1e6
    # Window statistics use the first submission of each task; re-submissions after eviction or failure are not new arrivals.
    n_windows = int((audit["last_event_s"] - TRACE_START_US / 1e6) // WINDOW_S)
    rows = []
    for w in range(n_windows):
        inside = tasks[(tasks.submit_s >= w * WINDOW_S) & (tasks.submit_s < (w + 1) * WINDOW_S)]
        counts = np.bincount(((inside.submit_s - w * WINDOW_S) // BIN_S).astype(int), minlength=WINDOW_S // BIN_S)
        rows.append({"window": w, "start_s": w * WINDOW_S, "tasks": int(len(inside)), "jobs": int(inside.job.nunique()),
                     "mean_per_min": float(counts.mean()), "cv": float(counts.std(ddof=1) / counts.mean()),
                     "peak_to_mean": float(counts.max() / counts.mean()), "min_per_min": int(counts.min()), "max_per_min": int(counts.max()),
                     "critical_share": float((inside.priority >= PRODUCTION).mean()), "counts": counts.tolist()})
    table = pd.DataFrame(rows)
    # Rule fixed before any scheduling run: 2 windows per class, no window in two classes.
    burst = table.sort_values(["peak_to_mean", "window"], ascending=[False, True]).window.head(2).tolist()
    rest = table[~table.window.isin(burst)]
    stable = rest.sort_values(["cv", "window"]).window.head(2).tolist()
    rest = rest[~rest.window.isin(stable)]
    median = float(table.cv.median())
    fluctuating = rest.assign(distance=(rest.cv - median).abs()).sort_values(["distance", "window"]).window.head(2).tolist()
    label = {**{w: "burst" for w in burst}, **{w: "stable" for w in stable}, **{w: "fluctuating" for w in fluctuating}}
    table["class"] = table.window.map(label).fillna("not selected")
    chosen = tasks[tasks.submit_s // WINDOW_S == tasks.submit_s // WINDOW_S].copy()
    chosen["window"] = (chosen.submit_s // WINDOW_S).astype(int)
    chosen = chosen[chosen.window.isin(label)]
    chosen["class"] = chosen.window.map(label)
    has_request, production = chosen.cpu > 0, chosen.priority >= PRODUCTION
    pools = {str(int(w)): {name: {"submitted": int(m.sum()), "without_cpu_request": int((m & ~has_request).sum()), "kept": int((m & has_request).sum()),
                                  "mean_cpu_of_kept": float(chosen.cpu[m & has_request].mean())}
                           for name, m in (("production", (chosen.window == w) & production), ("other", (chosen.window == w) & ~production))} for w in sorted(label)}
    chosen = chosen[has_request]
    chosen["offset_s"] = chosen.submit_s - chosen.window * WINDOW_S
    chosen["observed_runtime_s"] = np.where(chosen.last_end_event == 4, (chosen.last_end_us - chosen.first_schedule_us) / 1e6, np.nan)
    audit.update(windows=n_windows, median_cv=median, selected=[{"window": int(w), "class": c} for w, c in sorted(label.items())],
                 pools=pools, kept_tasks=int(len(chosen)),
                 last_event_of_kept_tasks={**{EVENTS[int(k)]: int(v) for k, v in chosen.last_end_event.value_counts().sort_index().items()}, "none in the shards read": int(chosen.last_end_event.isna().sum())},
                 rule="burst = 2 highest peak-to-mean ratios of arrivals per minute; stable = 2 lowest CV among the rest; fluctuating = 2 CVs closest to the median among the rest; ties by earlier window")
    table.drop(columns="counts").to_csv(OUT / "windows.csv", index=False)
    (OUT / "arrivals_per_minute.json").write_text(json.dumps({int(r["window"]): r["counts"] for r in rows}))
    chosen[["window", "class", "job", "index", "offset_s", "cpu", "ram", "priority", "sched_class", "n_submits", "n_evictions", "observed_runtime_s"]].to_csv(OUT / "tasks_selected_windows.csv.gz", index=False)
    (OUT / "audit.json").write_text(json.dumps(audit, indent=1))
    pd.set_option("display.width", 200)
    print(table.drop(columns=["counts", "start_s"]).round(3).to_string(index=False))
    print(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
