"""E02 -- sensitivity of the capacity-penalty weights used by the annealers.

Calibration seeds (30, one chain) choose a scale; evaluation seeds (50, ten
chains) describe feasibility, violation size, original cost and gap.  The two
sets are disjoint.  No repair step exists: infeasible outputs stay infeasible.

Usage: python -m batteries.e02_penalty
"""

from __future__ import annotations

import argparse

import numpy as np

from uavsched import legacy_bridge as lb
from uavsched import solvers as sv
from uavsched.instance import BASE_PENALTY, evaluate
from uavsched.runner import load_config, run_jobs

CFG = load_config("E02")


def worker(job: dict) -> list[dict]:
    config = lb.find_config(job["scenario"])
    inst = lb.make(config, job["seed"])
    optimum = sv.exact_milp(inst, 60.0)
    greedy = {r: sv.run_greedy(inst, r) for r in sv.GREEDY}
    bound = sv.exchange_bound(inst)
    rows = []
    for scale in CFG["scales"]:
        pen = BASE_PENALTY * scale
        init = greedy[min(sv.GREEDY, key=lambda r: evaluate(inst, greedy[r], pen)["energy"])]
        for policy, offset in (("SA", 20_000), ("QFA", 10_000)):
            out = {k: [] for k in ("cost", "energy", "feasible", "overflow_total", "overflow_sq", "violated_cells", "deadline_critical")}
            infeasible_proposals = proposals = 0
            for chain in range(job["chains"]):
                # chain 0 reproduces the published stream; further chains use a disjoint offset
                seed = job["seed"] + offset if chain == 0 else 50_000_000 + 1_000 * (job["seed"] % 1_000_000) + 10 * chain + (policy == "QFA")
                a, energy, stats = sv.run_anneal(inst, init, pen, seed, config["iterations"], config["restarts"], policy)
                row = evaluate(inst, a, pen)
                for key in ("cost", "feasible", "overflow_total", "overflow_sq", "deadline_critical"):
                    out[key].append(row[key])
                out["energy"].append(energy)
                out["violated_cells"].append(row["violated_cells_edge"] + row["violated_cells_local"])
                infeasible_proposals += stats["infeasible_proposals"]
                proposals += stats["proposals"]
            rows.append({"split": job["split"], "scenario": job["scenario"], "seed": job["seed"], "scale": scale, "policy": policy,
                         "m_edge": pen[0], "m_local": pen[1], "exchange_bound": bound if np.isfinite(bound) else None,
                         "bound_applies": bool(np.isfinite(bound)), "optimum": optimum["cost"], "optimum_status": optimum["status"],
                         "infeasible_proposal_rate": infeasible_proposals / max(1, proposals), **out})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    jobs = []
    for name in CFG["scenarios"]:
        config = lb.find_config(name)
        start = 700_000 + CFG["calibration_offsets"][name]
        jobs += [{"job": f"cal/{name}/{k}", "split": "calibration", "scenario": name, "seed": start + k, "chains": 1} for k in range(30)]
        jobs += [{"job": f"eval/{name}/{k}", "split": "evaluation", "scenario": name, "seed": config["seed_start"] + k, "chains": CFG["chains"]} for k in range(50)]
    run_jobs("E02", jobs, worker, workers=args.workers, config=CFG)
