"""E01 -- controlled ablation of the proposal policy (uniform vs feasibility-biased).

Usage: python -m batteries.e01_ablation            # equal number of proposals
       python -m batteries.e01_ablation --draws    # same design, scenarios in which every seed is a new task set
       python -m batteries.e01_ablation --time     # equal wall-clock time (single process)
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from uavsched import kernel
from uavsched import legacy_bridge as lb
from uavsched import solvers as sv
from uavsched.instance import BASE_PENALTY, evaluate
from uavsched.runner import load_config, run_jobs

CFG = load_config("E01")


def instance_for(name: str, k: int):
    config = lb.find_config(name)
    return config, lb.make(config, config["seed_start"] + k), BASE_PENALTY * float(config.get("capacity_penalty_scale", 1.0))


def starts_for(inst, pen) -> dict[str, np.ndarray]:
    greedy = {r: sv.run_greedy(inst, r) for r in sv.GREEDY}
    best = min(sv.GREEDY, key=lambda r: evaluate(inst, greedy[r], pen)["energy"])
    return {"best": greedy[best], "Arrival": greedy["Arrival"]}


def worker(job: dict) -> list[dict]:
    config, inst, pen = instance_for(job["scenario"], job["k"])
    optimum = sv.exact_milp(inst, 60.0)
    starts = starts_for(inst, pen)
    rows = []
    for start in CFG["starts"]:
        for budget in CFG["proposals_per_task"]:
            iterations = config["iterations"] if budget == "published" else int(budget) * inst.n_tasks
            for policy in ("SA", "QFA"):
                costs, energies, feasible, total = [], [], [], {}
                t0 = time.perf_counter()
                for chain in range(CFG["chains_per_instance"]):
                    seed = 40_000_000 + 1_000 * job["index"] + chain  # same seed for both policies
                    a, energy, stats = sv.run_anneal(inst, starts[start], pen, seed, iterations, CFG["restarts"], policy)
                    row = evaluate(inst, a, pen)
                    costs.append(row["cost"])
                    energies.append(energy)
                    feasible.append(row["feasible"])
                    for key, value in stats.items():
                        total[key] = total.get(key, 0) + value
                rows.append({"scenario": job["scenario"], "k": job["k"], "tasks": inst.n_tasks, "start": start, "budget": budget,
                             "iterations": iterations, "policy": policy, "optimum": optimum["cost"], "optimum_status": optimum["status"],
                             "start_cost": evaluate(inst, starts[start], pen)["cost"], "costs": costs, "energies": energies,
                             "feasible": feasible, "elapsed_s": time.perf_counter() - t0, **total})
    return rows


def time_worker(job: dict) -> list[dict]:
    """Equal-time comparison: incremental scoring, no instrumentation, one process.

    QFA draws its proposal by rejection, which has the law of the published listing of all fitting options and does
    not grow with the options of a task; the listing is only timed (``QFA_scan``).
    The time per proposal is measured on every instance, with the runs of the methods interleaved."""
    arms = {"SA": ("SA", kernel.SCAN), "QFA": ("QFA", kernel.REJECTION), "QFA_scan": ("QFA", kernel.SCAN)}
    spec = CFG["equal_time"]
    rows = []
    for k in range(CFG["instances_per_scenario"]):
        _, inst, pen = instance_for(job["scenario"], k)
        init = starts_for(inst, pen)["best"]
        optimum = sv.exact_milp(inst, 60.0)["cost"]
        samples = {name: [] for name in arms}
        for repeat in range(spec["calibration_repeats"] + 1):
            for name, (policy, draws) in arms.items():
                t0 = time.perf_counter()
                sv.run_anneal(inst, init, pen, 1 + repeat, spec["probe_proposals"], 1, policy, full_eval=False, instrument=False, draws=draws)
                samples[name].append((time.perf_counter() - t0) / spec["probe_proposals"] * 1e9)
        ns = {policy: statistics.median(v[1:]) for policy, v in samples.items()}  # the first call loads compiled code
        rows += [{"kind": "calibration", "scenario": job["scenario"], "k": k, "policy": policy, "ns_per_proposal": ns[policy], "samples": samples[policy]} for policy in ns]
        for budget in spec["budgets_ms"]:
            order = ("SA", "QFA") if k % 2 == 0 else ("QFA", "SA")  # alternate to cancel drift
            for policy in order:
                iterations = max(10, int(budget * 1e6 / (CFG["restarts"] * ns[policy])))
                costs, feasible, spent = [], [], []
                for chain in range(spec["chains"]):
                    seed = 41_000_000 + 1_000 * (100 * job["index"] + k) + chain
                    t0 = time.perf_counter()
                    a, _, _ = sv.run_anneal(inst, init, pen, seed, iterations, CFG["restarts"], policy, full_eval=False, instrument=False, draws=arms[policy][1])
                    spent.append((time.perf_counter() - t0) * 1e3)
                    row = evaluate(inst, a, pen)
                    costs.append(row["cost"])
                    feasible.append(row["feasible"])
                rows.append({"kind": "run", "scenario": job["scenario"], "k": k, "budget_ms": budget, "policy": policy,
                             "iterations": iterations, "optimum": optimum, "costs": costs, "feasible": feasible, "elapsed_ms": spent})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--draws", action="store_true")
    args = parser.parse_args()
    if args.time:
        jobs = [{"job": f"time/{s}", "scenario": s, "index": i} for i, s in enumerate(CFG["equal_time"]["scenarios"])]
        run_jobs("E01_time", jobs, time_worker, workers=1, config=CFG)
    else:
        name = "E01_draws" if args.draws else "E01"
        chosen = {**CFG, **load_config(name)}
        jobs = [{"job": f"{s}/{k}", "scenario": s, "k": k, "index": chosen.get("first_index", 0) + 100 * i + k}
                for i, s in enumerate(chosen["scenarios"]) for k in range(chosen["instances_per_scenario"])]
        run_jobs(name, jobs, worker, workers=args.workers, config=chosen)
