"""E03 -- pressure-controlled scalability at N = 50 ... 1000.

Two resource policies keep the average edge pressure constant while N grows
(capacity per server grows / number of servers grows); the published rule is kept
as a reference with its archived seeds.  The slack-expanded QUBO is never built:
only its size is computed from the option counts.

Usage: python -m batteries.e03_scalability [--budget SECONDS]
       python -m batteries.e03_scalability --large    # N=1000, heterogeneous, 40 servers: ~0.7 GB per process
       python -m batteries.e03_scalability --time     # sequential timing subset
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from uavsched import kernel
from uavsched import legacy_bridge as lb
from uavsched import physical as ph
from uavsched import solvers as sv
from uavsched.instance import BASE_PENALTY, evaluate
from uavsched.runner import load_config, run_jobs

CFG = load_config("E03")
KEEP = ("cost", "energy", "feasible", "overflow_total", "deadline_all", "deadline_critical", "deadline_noncritical", "weighted_tardiness",
        "n_local", "n_edge", "n_cloud", "critical_edge", "critical_local", "critical_cloud", "util_edge", "peak_util_edge", "util_local")


def build(config: dict, seed: int):
    if config["policy"] == "published":
        return lb.make(dict(lb.scale_config(config["tasks"], 0), battery="main"), seed)
    legacy = {"name": config["name"], "tasks": config["tasks"], "critical": config["critical"], "slots": config["slots"],
              "edge_count": config["edge_count"], "edge_capacity": config["edge_capacity"], "local_capacity": config["local_capacity"],
              "pressure": "medium", "iterations": 0, "restarts": 3, "battery": "main"}
    if config["workload"] == "heterogeneous":
        legacy.update(battery="heterogeneous", heterogeneous=True)
    elif config["order"] == "uncorrelated":
        legacy.update(battery="non_adversarial", variant="random")
    return lb.make(legacy, seed)


def edge_work_pressure(inst) -> float:
    """Total edge work of the tasks divided by the total edge capacity of the horizon."""
    work = 0.0
    for a, b in zip(inst.opt_ptr[:-1], inst.opt_ptr[1:]):
        own = np.flatnonzero(inst.kind[a:b] == 1) + a
        if len(own):
            o = own[0]
            work += inst.load_amt[inst.load_ptr[o]:inst.load_ptr[o + 1]].sum()
    return float(work / inst.cap[inst.res == 0].sum())


def worker(job: dict) -> list[dict]:
    config = job["config"]
    t0 = time.perf_counter()
    inst = build(config, job["seed"])
    pen = BASE_PENALTY * CFG["penalty_scale"]
    base = {"config": config["name"], "group": config["group"], "policy": config["policy"], "workload": config["workload"], "order": config["order"],
            "target_pressure": config.get("pressure"), "tasks": inst.n_tasks, "seed": job["seed"], "options": inst.n_options,
            "generation_s": time.perf_counter() - t0, "edge_pressure": edge_work_pressure(inst), **{f"pressure_{k}": v for k, v in ph.pressure(inst).items()}}
    exact = sv.exact_milp(inst, CFG["milp_time_limit_s"])
    base.update(milp_status=exact["status"], milp_cost=exact["cost"], milp_bound=exact["bound"], milp_gap=exact["mip_gap"], milp_s=exact["runtime_s"], milp_columns=exact["columns"])
    rows, greedy = [], {}
    if exact["assignment"] is not None:
        rows.append({**base, "method": "MILP", "start": None, "budget": None, "runtime_s": exact["runtime_s"], **{k: v for k, v in evaluate(inst, exact["assignment"], pen).items() if k in KEEP}})
    for rule in sv.GREEDY:
        t0 = time.perf_counter()
        greedy[rule] = sv.run_greedy(inst, rule)
        spent = time.perf_counter() - t0
        rows.append({**base, "method": rule, "start": None, "budget": None, "runtime_s": spent, **{k: v for k, v in evaluate(inst, greedy[rule], pen).items() if k in KEEP}})
    best = min(sv.GREEDY, key=lambda r: evaluate(inst, greedy[r], pen)["energy"])
    for start in CFG["starts"]:
        init = greedy[best if start == "best" else start]
        t0 = time.perf_counter()
        a, _ = sv.run_local(inst, init, pen)
        rows.append({**base, "method": "Local", "start": start, "budget": None, "best_greedy": best, "runtime_s": time.perf_counter() - t0, **{k: v for k, v in evaluate(inst, a, pen).items() if k in KEEP}})
        for budget in CFG["proposals_per_task"]:
            for policy, offset in (("SA", 20_000), ("QFA", 10_000)):
                t0 = time.perf_counter()
                a, _, stats = sv.run_anneal(inst, init, pen, job["seed"] + offset, budget * inst.n_tasks, CFG["restarts"], policy)
                rows.append({**base, "method": policy, "start": start, "budget": budget, "best_greedy": best, "runtime_s": time.perf_counter() - t0,
                             "infeasible_proposals": stats["infeasible_proposals"], "proposals": stats["proposals"], "accepted": stats["accepted"],
                             **{k: v for k, v in evaluate(inst, a, pen).items() if k in KEEP}})
    return rows


def time_worker(job: dict) -> list[dict]:
    """Same solvers, one process, incremental scoring for both annealers; compiled code is loaded before the clock starts.

    ``QFA`` draws its proposal by rejection and ``QFA_scan`` lists all fitting options, as published: same law, different time."""
    arms = {"SA": ("SA", kernel.SCAN), "QFA": ("QFA", kernel.REJECTION), "QFA_scan": ("QFA", kernel.SCAN)}
    config = job["config"]
    inst = build(config, job["seed"])
    pen = BASE_PENALTY * CFG["penalty_scale"]
    rows = []
    for rule in sv.GREEDY:
        init = sv.run_greedy(inst, rule)
    for policy, draws in arms.values():
        sv.run_anneal(inst, init, pen, 1, 10, 1, policy, full_eval=False, instrument=False, draws=draws)
    for rule in sv.GREEDY:
        t0 = time.perf_counter()
        init = sv.run_greedy(inst, rule)
        rows.append({"method": rule, "budget": None, "runtime_s": time.perf_counter() - t0})
    for budget in CFG["proposals_per_task"]:
        for name, (policy, draws) in arms.items():
            t0 = time.perf_counter()
            sv.run_anneal(inst, init, pen, 1, budget * inst.n_tasks, CFG["restarts"], policy, full_eval=False, instrument=False, draws=draws)
            rows.append({"method": name, "budget": budget, "runtime_s": time.perf_counter() - t0})
    exact = sv.exact_milp(inst, CFG["milp_time_limit_s"])
    rows.append({"method": "MILP", "budget": None, "runtime_s": exact["runtime_s"], "status": exact["status"]})
    return [{"config": config["name"], "tasks": inst.n_tasks, "policy": config["policy"], "options": inst.n_options, "seed": job["seed"], **r} for r in rows]


def is_large(config: dict) -> bool:
    return config["workload"] == "heterogeneous" and config["policy"] == "servers" and config["tasks"] == 1000


def build_jobs() -> list[dict]:
    jobs = []
    for index, config in enumerate(CFG["configs"]):
        for k in range(config["seeds"]):
            seed = 10_000_000 + config["tasks"] * 1000 + k if config["policy"] == "published" else 20_000_000 + 100_000 * index + k
            jobs.append({"job": f"{config['name']}/{k}", "config": config, "seed": seed})
    return sorted(jobs, key=lambda j: -j["config"]["tasks"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--budget", type=float, default=None)
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    if args.time:
        wanted = [c for c in CFG["configs"] if c["group"] == "core" and c.get("pressure") == 1.25]
        jobs = [{"job": f"time/{c['name']}/{k}", "config": c, "seed": 60_000_000 + k} for c in wanted for k in range(5)]
        run_jobs("E03_time", jobs, time_worker, workers=1, config=CFG)
    else:
        jobs = [j for j in build_jobs() if is_large(j["config"]) == args.large]
        run_jobs("E03_large" if args.large else "E03", jobs, worker, workers=args.workers, config=CFG, budget_s=args.budget)
