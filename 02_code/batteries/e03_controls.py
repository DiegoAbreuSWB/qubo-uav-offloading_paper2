"""E03_controls -- three controls of the scalability sweep, added after its results had been reviewed.

* ``same_time``: from arrival order at the published temperature, SA with the run time
  of QFA (E03 compares them at equal numbers of proposals);
* ``warm``: from the best greedy schedule with a start temperature chosen on separate
  seeds (at the published one the chains leave the start and return it unchanged when
  N is large);
* ``per_option``: from arrival order, a number of proposals proportional to the options
  of a task.  With a growing number of servers the options grow with N, and a fixed
  number of proposals per task then dilutes the search.

Instances are those of E03 (same configurations and seeds), so rows can be joined.
QFA draws its proposal by rejection: same law as in E03, which lists all fitting options.

Usage: python -m batteries.e03_controls --calibrate
       python -m batteries.e03_controls --ratio        # machine otherwise idle
       python -m batteries.e03_controls [--workers 10]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from batteries.e03_scalability import CFG as MAIN
from batteries.e03_scalability import KEEP, build, build_jobs, is_large
from uavsched import kernel
from uavsched import solvers as sv
from uavsched.instance import BASE_PENALTY, evaluate
from uavsched.runner import CONFIGS, load_config, load_rows, normal_scheduling, run_jobs

CFG = load_config("E03_controls")
PEN = BASE_PENALTY * MAIN["penalty_scale"]
CONFIG = {c["name"]: c for c in MAIN["configs"] if c["group"] != "published_rule"}


def starts(inst) -> dict[str, np.ndarray]:
    greedy = {r: sv.run_greedy(inst, r) for r in sv.GREEDY}
    best = min(sv.GREEDY, key=lambda r: evaluate(inst, greedy[r], PEN)["energy"])
    return {"Arrival": greedy["Arrival"], "best": greedy[best]}


def run(inst, init, policy: str, seed: int, proposals_per_task: float, t_start: float) -> dict:
    hot, cold = sv.cooling(t_start)
    t0 = time.perf_counter()
    a, _, stats = sv.run_anneal(inst, init, PEN, seed, round(proposals_per_task * inst.n_tasks), MAIN["restarts"], policy, full_eval=False, t_start=hot, t_end=cold, draws=kernel.REJECTION)
    e = evaluate(inst, a, PEN)
    return {"t_start": t_start, "proposals_per_task": proposals_per_task, "runtime_s": time.perf_counter() - t0, "proposals": stats["proposals"], **{k: e[k] for k in KEEP}}


def worker(job: dict) -> list[dict]:
    config, seed, budget = job["config"], job["seed"], CFG["proposals_per_task"]
    inst = build(config, seed)
    init = starts(inst)
    base = {"config": config["name"], "seed": seed, "options_per_task": inst.n_options / inst.n_tasks, "best_greedy_cost": evaluate(inst, init["best"], PEN)["cost"]}
    if "grid" in job:
        return [{**base, "method": p, **run(inst, init["best"], p, seed + o, budget, t)} for t in job["grid"] for p, o in (("SA", 20_000), ("QFA", 10_000))]
    warm = json.loads((CONFIGS / "E03_controls.calibration.json").read_text(encoding="utf-8"))["t_start"]
    ratio = json.loads((CONFIGS / "E03_controls.time_ratio.json").read_text(encoding="utf-8"))["ratio"][config["name"]]
    rows = [{"arm": "same_time", "start": "Arrival", "method": "SA_time", **run(inst, init["Arrival"], "SA", seed + 30_000, budget * ratio["Arrival"], sv.T_START)}]
    rows += [{"arm": "warm", "start": "best", "method": m, **run(inst, init["best"], p, seed + o, budget * f, warm)}
             for m, p, o, f in (("SA", "SA", 20_000, 1.0), ("QFA", "QFA", 10_000, 1.0), ("SA_time", "SA", 30_000, ratio["best"]))]
    if config["name"] in CFG["per_option"]["configs"]:
        scaled = budget * base["options_per_task"] / CFG["per_option"]["reference_options"]
        rows += [{"arm": "per_option", "start": "Arrival", "method": p, **run(inst, init["Arrival"], p, seed + o, scaled, sv.T_START)} for p, o in (("SA", 20_000), ("QFA", 10_000))]
    return [{**base, **r} for r in rows]


def calibration_jobs() -> list[dict]:
    rule = CFG["warm"]
    return [{"job": f"{c['name']}/{k}", "config": c, "seed": 30_000_000 + 100_000 * i + k, "grid": rule["temperatures"]}
            for i, c in enumerate(CONFIG.values()) if c["pressure"] > 1 and not is_large(c) for k in range(rule["seeds"])]


def calibrate(workers: int) -> None:
    run_jobs("E03_controls_calibration", calibration_jobs(), worker, workers=workers, config=CFG)
    r = load_rows("E03_controls_calibration")
    r["ratio"] = np.where(r.feasible, r.cost / r.best_greedy_cost, 1.0)
    r["tasks"] = r.config.map(lambda n: CONFIG[n]["tasks"])
    table = r.groupby("t_start").ratio.mean()
    chosen = float(table.idxmin())
    (CONFIGS / "E03_controls.calibration.json").write_text(json.dumps({"t_start": chosen, "rule": CFG["warm"], "mean_cost_relative_to_start": {f"{t:g}": float(v) for t, v in table.items()}}, indent=1), encoding="utf-8")
    print(f"T_start for warm starts: {chosen:g}\n{r.pivot_table(index='t_start', columns=['method', 'tasks'], values='ratio').round(4).to_string()}")


def measure_ratio(instances: int = 3, repeats: int = 3) -> None:
    normal_scheduling()
    warm = json.loads((CONFIGS / "E03_controls.calibration.json").read_text(encoding="utf-8"))["t_start"]
    arms = {"SA": ("SA", kernel.SCAN), "QFA": ("QFA", kernel.REJECTION), "QFA_scan": ("QFA", kernel.SCAN)}
    out, listed = {}, {}
    for i, c in enumerate(CONFIG.values()):
        values, scan = {"Arrival": [], "best": []}, {"Arrival": [], "best": []}
        for k in range(1 if is_large(c) else instances):
            inst = build(c, 30_000_000 + 100_000 * i + k)
            init = starts(inst)
            steps = 200 * inst.n_tasks  # a fifth of the budget: the time per proposal is what is measured
            for name, t in (("Arrival", sv.T_START), ("best", warm)):
                spent = {arm: [] for arm in arms}
                for r in range(repeats + 1):
                    for arm, (p, draws) in arms.items():
                        part = 5 if arm == "QFA_scan" else 1  # slow and only for information
                        t0 = time.perf_counter()
                        sv.run_anneal(inst, init[name], PEN, 1 + r, steps // part, MAIN["restarts"], p, full_eval=False, instrument=False, t_start=t, t_end=sv.cooling(t)[1], draws=draws)
                        spent[arm].append((time.perf_counter() - t0) * part)
                values[name].append(float(np.median(spent["QFA"][1:]) / np.median(spent["SA"][1:])))
                scan[name].append(float(np.median(spent["QFA_scan"][1:]) / np.median(spent["SA"][1:])))
        out[c["name"]], listed[c["name"]] = ({k: round(float(np.median(v)), 2) for k, v in x.items()} for x in (values, scan))
        print(c["name"], out[c["name"]], "| listing all options:", listed[c["name"]], flush=True)
    (CONFIGS / "E03_controls.time_ratio.json").write_text(json.dumps({"ratio": out, "ratio_scan": listed, "how": "median over calibration instances of the run time of QFA over that of SA for equal proposals; incremental scoring, no counters, one process, interleaved runs, nothing else active"}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--ratio", action="store_true")
    parser.add_argument("--large", action="store_true", help="N=1000, heterogeneous, 40 servers: ~0.7 GB per process")
    args = parser.parse_args()
    if args.calibrate:
        calibrate(args.workers)
    elif args.ratio:
        measure_ratio()
    else:
        jobs = [j for j in build_jobs() if j["config"]["name"] in CONFIG and is_large(j["config"]) == args.large]
        run_jobs("E03_controls_large" if args.large else "E03_controls", jobs, worker, workers=args.workers, config=CFG)
