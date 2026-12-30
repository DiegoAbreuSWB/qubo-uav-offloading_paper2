"""E00a -- regression of the published classical batteries and exact references.

For every published (scenario, seed) pair of the main, heterogeneous,
non-adversarial, overload and cloud-relief batteries, rebuild the instance with
the untouched legacy generator, re-run the seven comparators with the compiled
engine, compare each cost with the archived value, and certify the optimum with
branch-and-bound and with HiGHS.  The scalability sweep and the penalty sweep are
compared in the same way.

Usage: python -m batteries.e00_regression [--workers 8]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from uavsched import legacy_bridge as lb
from uavsched import solvers as sv
from uavsched.runner import ROOT, run_jobs

HIST = ROOT / "01_audit" / "historical_results"
OLD = {"Arrival": "Greedy arrival", "Cost": "Greedy cost", "EDF": "EDF", "Priority": "Priority-aware",
       "Local": "Local search", "SA": "Classical SA unrestricted", "QFA": "QUBO feasible annealing"}
FILES = {
    "main": (HIST / "outputs/article_extended_qubo/extended_method_details.csv", "config", None),
    "heterogeneous": (HIST / "outputs/heterogeneous_duration/heterogeneous_method_details.csv", "scenario", lb.LABELS),
    "non_adversarial": (HIST / "outputs/non_adversarial/non_adversarial_method_details.csv", "scenario", lb.LABELS),
    "cloud_relief": (HIST / "data/cloud_relief_details.csv", "scenario", None),
}


def archived(battery: str) -> dict[tuple[str, int, str], float]:
    """Archived costs keyed by (configuration name, seed, method)."""
    if battery == "overload":  # only criticality metrics were archived for this battery
        path, field, labels, value = HIST / "data/deadline_criticality_metrics.csv", "scenario", None, "priority_weighted_tardiness"
    else:
        (path, field, labels), value = FILES[battery], "total_cost"
    with open(path, newline="", encoding="utf-8") as fh:
        return {(r[field], int(r["seed"]), r["method"]): float(r[value]) for r in csv.DictReader(fh)}


def worker(job: dict) -> list[dict]:
    if job["type"] == "scale":
        return scale_worker(job)
    if job["type"] == "penalty":
        return penalty_worker(job)
    config = lb.find_config(job["config"])
    rows = []
    old = archived(config["battery"])
    for seed in job["seeds"]:
        inst = lb.make(config, seed)
        result = sv.solve_all(inst, seed, config["iterations"], config["restarts"], float(config.get("capacity_penalty_scale", 1.0)))
        milp = sv.exact_milp(inst, 60.0)
        lp = sv.exact_milp(inst, 60.0, relax=True)
        incumbent = min(r["energy"] for r in result.values() if r["feasible"])
        bnb = sv.exact_bnb(inst, upper=incumbent + 1e-6, node_limit=job["node_limit"])
        base = {"type": "scenario", "battery": config["battery"], "config": config["name"], "seed": seed,
                "tasks": inst.n_tasks, "options": inst.n_options, "exchange_bound": sv.exchange_bound(inst),
                "milp_status": milp["status"], "milp_cost": milp["cost"], "milp_bound": milp["bound"],
                "milp_gap": milp["mip_gap"], "milp_nodes": milp["nodes"], "milp_runtime_s": milp["runtime_s"],
                "lp_cost": lp["cost"], "lp_integral": lp.get("integral"),
                "bnb_status": bnb["status"], "bnb_cost": bnb["cost"], "bnb_nodes": bnb["nodes"], "bnb_runtime_s": bnb["runtime_s"]}
        name = lb.LABELS[config["name"]] if FILES.get(config["battery"], (0, 0, None))[2] else config["name"]
        for method, row in result.items():
            value = old.get((name, seed, OLD[method]))
            measured = row["weighted_tardiness"] if config["battery"] == "overload" else row["energy"]
            rows.append({**base, "method": method, "archived": value, "archived_metric": "weighted_tardiness" if config["battery"] == "overload" else "cost",
                         "recomputed": measured, **{k: v for k, v in row.items() if k != "assignment"}})
    return rows


def scale_worker(job: dict) -> list[dict]:
    """Published scalability sweep: arrival start, historical rule and budget."""
    config = lb.scale_config(job["tasks"], 0)
    seed = job["seed"]
    inst = lb.make(dict(config, battery="main"), seed)
    result = sv.solve_all(inst, seed, config["iterations"], config["restarts"], init_rule="Arrival",
                          sa_offset=job["sa_offset"], qfa_offset=job["qfa_offset"], methods=("Arrival", "Local", "SA", "QFA"))
    milp = sv.exact_milp(inst, 120.0)
    pressure = config["tasks"] / (config["edge_count"] * config["edge_capacity"] * config["slots"])
    return [{"type": "scale", "battery": "scalability", "config": config["name"], "seed": seed, "method": m,
             "tasks": inst.n_tasks, "options": inst.n_options, "average_pressure": pressure,
             "milp_status": milp["status"], "milp_cost": milp["cost"], "milp_bound": milp["bound"],
             "milp_gap": milp["mip_gap"], "milp_runtime_s": milp["runtime_s"], "milp_columns": milp["columns"],
             "archived": job["archived"][m], "archived_metric": "cost", "recomputed": r["energy"],
             **{k: v for k, v in r.items() if k != "assignment"}} for m, r in result.items()]


def penalty_worker(job: dict) -> list[dict]:
    """Published penalty sweep (30 calibration seeds per cell), row by row."""
    config = lb.find_config(job["config"])
    rows = []
    for seed in job["seeds"]:
        inst = lb.make(config, seed)
        result = sv.solve_all(inst, seed, config["iterations"], config["restarts"], job["scale"], methods=("SA", "QFA"))
        rows += [{"type": "penalty", "battery": "penalty", "config": config["name"], "scale": job["scale"], "seed": seed,
                  "method": m, **{k: v for k, v in r.items() if k != "assignment"}} for m, r in result.items()]
    return rows


def build_jobs() -> list[dict]:
    jobs = []
    for battery in lb.BATTERIES:
        for config in lb.configs(battery):
            seeds = [config["seed_start"] + k for k in range(config["seeds"])]
            for a in range(0, len(seeds), 10):
                # Branch-and-bound is exponential: cap it above the exactly solved sizes and record truncation.
                limit = 200_000_000 if config["tasks"] <= 8 else 20_000_000
                jobs.append({"job": f"{config['name']}/{seeds[a]}", "type": "scenario", "config": config["name"],
                             "seeds": seeds[a:a + 10], "node_limit": limit})
    with open(HIST / "outputs/scalability/scalability_details.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            jobs.append({"job": f"scale_{r['tasks']}/{r['seed']}", "type": "scale", "tasks": int(r["tasks"]), "seed": int(r["seed"]),
                         "sa_offset": 20_000, "qfa_offset": 10_000,
                         "archived": {"Arrival": float(r["greedy_cost"]), "Local": float(r["local_cost"]) if r["local_cost"] else None,
                                      "SA": float(r["sa_cost"]), "QFA": float(r["qubo_cost"])}})
    sweep = lb.legacy("penalty_resensitivity_sweep")
    for config in sweep.reference_scenarios():
        for scale in sweep.SCALES:
            start = 700_000 + sweep.SCENARIO_SEED_OFFSETS[config["name"]]
            jobs.append({"job": f"penalty/{config['name']}/{scale}", "type": "penalty", "config": config["name"], "scale": scale,
                         "seeds": [start + k for k in range(sweep.SEEDS_PER_SCALE)]})
    jobs.sort(key=lambda j: -j.get("tasks", 0))
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--budget", type=float, default=None)
    args = parser.parse_args()
    run_jobs("E00", build_jobs(), worker, workers=args.workers, budget_s=args.budget)
