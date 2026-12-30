"""E03_equal_time -- the equal-time control of the scalability sweep, with time ratios measured with the full budget.

E03_controls gives SA the number of proposals that it completes in the run time of QFA.  Those ratios were measured
with a fifth of the budget.  With a growing number of servers some of them are lower than the ratios of full-budget
runs, which leaves SA with too little time and favors QFA (found by the second independent review).  This battery
measures the ratio again with the full budget and repeats SA with it, in every configuration with scarce capacity and
from both starts.  Its rows replace the SA_time rows of E03_controls in the paper; QFA is not run again.

Usage: python -m batteries.e03_equal_time --ratio                 # machine otherwise idle
       python -m batteries.e03_equal_time [--workers 4]
       python -m batteries.e03_equal_time --large --workers 1     # about 0.7 GB per process
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from batteries.e03_controls import CONFIG, PEN, run, starts
from batteries.e03_scalability import CFG as MAIN
from batteries.e03_scalability import build, build_jobs, is_large
from uavsched import kernel
from uavsched import solvers as sv
from uavsched.instance import evaluate
from uavsched.runner import CONFIGS, load_config, normal_scheduling, run_jobs

CFG = load_config("E03_equal_time")
RATIO = CONFIGS / "E03_equal_time.time_ratio.json"
SCARCE = {name: (i, c) for i, (name, c) in enumerate(CONFIG.items()) if c["pressure"] > 1}
ARMS = {"Arrival": "same_time", "best": "warm"}  # names of the arms in E03_controls


def temperatures() -> dict[str, float]:
    warm = json.loads((CONFIGS / "E03_controls.calibration.json").read_text(encoding="utf-8"))["t_start"]
    return {"Arrival": sv.T_START, "best": warm}


def worker(job: dict) -> list[dict]:
    config, seed = job["config"], job["seed"]
    inst = build(config, seed)
    init = starts(inst)
    ratio = json.loads(RATIO.read_text(encoding="utf-8"))["ratio"][config["name"]]
    base = {"config": config["name"], "seed": seed, "options_per_task": inst.n_options / inst.n_tasks, "best_greedy_cost": evaluate(inst, init["best"], PEN)["cost"]}
    return [{**base, "arm": ARMS[start], "start": start, "method": "SA_time", **run(inst, init[start], "SA", seed + 30_000, CFG["proposals_per_task"] * ratio[start], t)} for start, t in temperatures().items()]


def measure_ratio() -> None:
    normal_scheduling()
    rule, out = CFG["ratio"], {}
    for name, (i, c) in SCARCE.items():
        found = {start: [] for start in ARMS}
        for k in range(1 if is_large(c) else rule["instances"]):
            inst = build(c, 30_000_000 + 100_000 * i + k)
            init = starts(inst)
            for start, t in temperatures().items():
                spent = {"SA": [], "QFA": []}
                for r in range(rule["repeats"] + 1):
                    steps = CFG["proposals_per_task"] * inst.n_tasks if r else 20 * inst.n_tasks  # the first round only loads code and data
                    for policy in spent:
                        t0 = time.perf_counter()
                        sv.run_anneal(inst, init[start], PEN, 1 + r, steps, MAIN["restarts"], policy, full_eval=False, instrument=False, t_start=t, t_end=sv.cooling(t)[1], draws=kernel.REJECTION)
                        spent[policy].append(time.perf_counter() - t0)
                found[start].append(float(np.median(spent["QFA"][1:]) / np.median(spent["SA"][1:])))
        out[name] = {start: round(float(np.median(v)), 2) for start, v in found.items()}
        print(name, out[name], flush=True)
    RATIO.write_text(json.dumps({"ratio": out, "how": rule["how"]}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ratio", action="store_true")
    parser.add_argument("--large", action="store_true", help="N=1000, heterogeneous, 40 servers")
    args = parser.parse_args()
    if args.ratio:
        measure_ratio()
    else:
        jobs = [j for j in build_jobs() if j["config"]["name"] in SCARCE and is_large(j["config"]) == args.large]
        run_jobs("E03_equal_time_large" if args.large else "E03_equal_time", jobs, worker, workers=args.workers, config=CFG)
