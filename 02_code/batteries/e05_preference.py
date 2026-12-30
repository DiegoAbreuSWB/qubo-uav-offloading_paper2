"""E05 control -- the controlled scenarios without the preferred edge slot and server.

The published cost charges an edge option for leaving a slot and a server that the generator prefers for each task.
This control removes both charges, prices waiting at the edge as onboard, and solves every instance again next to the
published version (which must reproduce E00 and E03).

Usage: python -m batteries.e05_preference [--workers 8]
"""

from __future__ import annotations

import argparse

import numpy as np

from batteries import e03_scalability as e03
from uavsched import controlled as ct
from uavsched import legacy_bridge as lb
from uavsched import solvers as sv
from uavsched.instance import evaluate
from uavsched.runner import load_config, run_jobs

CFG = load_config("E05_preference")
KEEP = ("cost", "feasible", "overflow_total", "deadline_all", "deadline_critical", "weighted_tardiness", "n_local", "n_edge", "n_cloud", "critical_edge", "critical_local", "critical_cloud", "init_rule")


def margins(inst, assignment) -> dict:
    """Mean slack before the deadline and mean waiting of the critical tasks, in slots."""
    a = np.asarray(assignment)[inst.critical]
    if not len(a):
        return {"critical_slack": None, "critical_waiting": None}
    return {"critical_slack": float(np.mean(inst.deadline[inst.critical] - inst.completion[a])), "critical_waiting": float(np.mean(inst.slot[a] - inst.release[inst.critical]))}


def worker(job: dict) -> list[dict]:
    config, rows = job["config"], []
    for seed in job["seeds"]:
        for arm in CFG["arms"]:
            inst = lb.make(config, seed) if arm == "published" else ct.without_preference(config, seed)
            base = {"battery": job["battery"], "config": config["name"], "arm": arm, "seed": seed, "tasks": inst.n_tasks}
            milp = sv.exact_milp(inst, CFG["milp_time_limit_s"])
            base.update(milp_status=milp["status"], optimum=milp["cost"], milp_bound=milp["bound"], milp_runtime_s=milp["runtime_s"], exchange_bound=sv.exchange_bound(inst))
            if milp["assignment"] is not None:
                rows.append({**base, "method": "MILP", **{k: v for k, v in evaluate(inst, milp["assignment"]).items() if k in KEEP}, **margins(inst, milp["assignment"])})
            for method, row in sv.solve_all(inst, seed, config["iterations"], config["restarts"], float(config.get("capacity_penalty_scale", 1.0))).items():
                rows.append({**base, "method": method, **{k: v for k, v in row.items() if k in KEEP}, **margins(inst, row["assignment"])})
    return rows


def build_jobs() -> list[dict]:
    jobs = []
    for battery in lb.BATTERIES:
        for config in lb.configs(battery):
            seeds = [config["seed_start"] + k for k in range(config["seeds"])]
            jobs += [{"job": f"{config['name']}/{seeds[a]}", "battery": battery, "config": config, "seeds": seeds[a:a + 10]} for a in range(0, len(seeds), 10)]
    sweep = CFG["sweep"]
    for index, c in enumerate(e03.CFG["configs"]):
        if c["group"] == sweep["group"] and c["tasks"] in sweep["tasks"] and c.get("pressure") in sweep["pressure"]:
            config = {"name": c["name"], "tasks": c["tasks"], "critical": c["critical"], "slots": c["slots"], "edge_count": c["edge_count"], "edge_capacity": c["edge_capacity"],
                      "local_capacity": c["local_capacity"], "pressure": "medium", "battery": "main", "iterations": sweep["proposals_per_task"] * c["tasks"], "restarts": CFG["restarts"]}
            jobs += [{"job": f"{c['name']}/{k}", "battery": "sweep", "config": config, "seeds": [20_000_000 + 100_000 * index + k]} for k in range(c["seeds"])]
    return sorted(jobs, key=lambda j: -j["config"]["tasks"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run_jobs("E05_preference", build_jobs(), worker, workers=args.workers, config=CFG)
