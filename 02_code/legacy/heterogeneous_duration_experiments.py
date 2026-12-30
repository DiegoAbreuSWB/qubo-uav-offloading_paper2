"""Heterogeneous-duration battery.

Every other battery in this repository implicitly uses p_ij=1 (main
7-scenario battery) or a fixed, destination-only duration pattern
(Overload: local=2/edge=1/cloud=3; Cloud-relief: local=cloud=2/edge=1),
and c_i=1 everywhere. Capacity accounting is interval-based and
c_i-weighted; this module tests that the generalized model works beyond
the c_i=p_ij=1 special case, with an actual multi-valued, per-task random
duration/demand draw across many seeds. It does not replace the main
battery.

p_local in {1,2,3}, p_edge in {1,2}, p_cloud in {1,2,3}, drawn
per-task (not per-scenario) with a seeded RNG independent of the task
generator's own RNG stream. c_i drawn per task from {1,1,2} (skewed
toward 1 so instances are usually satisfiable, matching how the main
battery's local_capacity=1 already keeps things solvable).
"""

from __future__ import annotations

import csv
import random
import time
from pathlib import Path
from typing import Any

import run_article_extended_experiments as base
import additional_experiments as ae

OUTPUT_DIR = Path("outputs") / "heterogeneous_duration"

HETEROGENEOUS_CONFIGS = [
    {
        "name": "het_small",
        "tasks": 8,
        "critical": 3,
        "slots": 6,
        "edge_count": 1,
        "edge_capacity": 2,
        "local_capacity": 2,
        "pressure": "medium",
        "iterations": 1200,
        "restarts": 3,
        "seeds": 50,
        "heterogeneous": True,
    },
    {
        "name": "het_medium",
        "tasks": 12,
        "critical": 4,
        "slots": 7,
        "edge_count": 2,
        "edge_capacity": 2,
        "local_capacity": 2,
        "pressure": "medium",
        "iterations": 1500,
        "restarts": 3,
        "seeds": 50,
        "heterogeneous": True,
    },
    {
        "name": "het_high",
        "tasks": 16,
        "critical": 6,
        "slots": 8,
        "edge_count": 2,
        "edge_capacity": 2,
        "local_capacity": 2,
        "pressure": "high",
        "iterations": 1800,
        "restarts": 3,
        "seeds": 50,
        "heterogeneous": True,
    },
]

DURATION_CHOICES = {"local": (1, 2, 3), "edge": (1, 2), "cloud": (1, 2, 3)}
DEMAND_CHOICES = (1.0, 1.0, 2.0)

SCENARIO_LABELS = {"het_small": "HET-S", "het_medium": "HET-M", "het_high": "HET-H"}


def build_costs_heterogeneous(tasks: list[base.Task], config: dict[str, Any], seed: int):
    rng = random.Random(seed * 7 + 1)  # independent stream from the task generator's own RNG
    demand_by_task = {task.id: rng.choice(DEMAND_CHOICES) for task in tasks}
    duration_by_task = {
        task.id: {kind: rng.choice(choices) for kind, choices in DURATION_CHOICES.items()} for task in tasks
    }
    slots = int(config["slots"])
    feasible: dict[int, list[tuple[str, int]]] = {}
    costs: dict[tuple[int, str, int], dict[str, Any]] = {}
    for task in tasks:
        options: list[tuple[str, int]] = []
        compute_demand = demand_by_task[task.id]
        for destination, slot in base.feasible_options(task, slots, config["edge_count"]):
            kind = base.destination_kind(destination)
            duration = duration_by_task[task.id][kind]
            completion_slot = slot + duration
            if completion_slot > slots:
                continue
            start_delay = slot - task.release_slot
            lateness = max(0, completion_slot - task.deadline_slot)
            if task.kind == "low":
                edge_good, local_base, cloud_base = 3.0, 20.0, 60.0
            elif task.kind == "normal":
                edge_good, local_base, cloud_base = 5.0, 32.0, 75.0
            else:
                edge_good, local_base, cloud_base = 2.0, 140.0, 190.0
            if destination.startswith("edge_"):
                edge_id = int(destination.split("_")[1])
                edge_mismatch = 0.0 if edge_id == task.preferred_edge else 10.0
                slot_penalty = 0.0 if slot == task.preferred_edge_slot else 15.0 + 8.0 * abs(slot - task.preferred_edge_slot)
                base_cost = (edge_good + edge_mismatch + slot_penalty) * compute_demand
            elif destination == "local":
                base_cost = (local_base + 3.0 * start_delay) * compute_demand
            else:
                base_cost = (cloud_base + 6.0 * start_delay) * compute_demand
            deadline_multiplier = 115.0 if task.kind != "critical" else 165.0
            options.append((destination, slot))
            costs[(task.id, destination, slot)] = {
                "task_id": task.id,
                "destination": destination,
                "slot": slot,
                "completion_slot": completion_slot,
                "duration": duration,
                "compute_demand": compute_demand,
                "objective": base_cost + deadline_multiplier * task.priority * lateness,
                "deadline_ok": completion_slot <= task.deadline_slot,
            }
        feasible[task.id] = options
    return feasible, costs


def build_heterogeneous_instance(config: dict[str, Any], seed: int):
    tasks = base.generate_instance(config, seed)
    feasible, costs = build_costs_heterogeneous(tasks, config, seed)
    return tasks, feasible, costs


def run_all_methods_heterogeneous(config: dict[str, Any], seed: int):
    tasks, feasible, costs = build_heterogeneous_instance(config, seed)
    variables, terms = base.qubo_size(tasks, feasible, costs, config)

    assignments: dict[str, dict[int, tuple[str, int]]] = {}
    results: dict[str, dict[str, Any]] = {}
    for fn in (base.greedy_arrival, base.greedy_cost, base.edf, base.priority_aware):
        assignment, result = fn(tasks, feasible, costs, config)
        assignments[result["method"]] = assignment
        results[result["method"]] = result

    best_greedy_method = min(
        ("Greedy arrival", "Greedy cost", "EDF", "Priority-aware"), key=lambda m: results[m]["total_cost"]
    )
    best_greedy_assignment = assignments[best_greedy_method]

    local_assignment, local_result = base.local_search(tasks, feasible, costs, config, best_greedy_assignment)
    assignments["Local search"] = local_assignment
    results["Local search"] = local_result

    sa_assignment, sa_result = base.simulated_annealing(
        tasks, feasible, costs, config, initial_assignment=best_greedy_assignment,
        seed=seed + 20_000, iterations=config["iterations"], restarts=config["restarts"],
        method_name="Classical SA unrestricted", neighbor_fn=base.neighbor,
    )
    assignments["Classical SA unrestricted"] = sa_assignment
    results["Classical SA unrestricted"] = sa_result

    start = time.perf_counter()
    qubo_assignment, qubo_result = base.simulated_annealing(
        tasks, feasible, costs, config, initial_assignment=best_greedy_assignment,
        seed=seed + 10_000, iterations=config["iterations"], restarts=config["restarts"],
        method_name="QUBO feasible annealing", neighbor_fn=base.feasible_biased_neighbor,
    )
    runtime_qubo = time.perf_counter() - start
    assignments["QUBO feasible annealing"] = qubo_assignment
    results["QUBO feasible annealing"] = qubo_result

    return tasks, feasible, costs, assignments, results, variables, terms, runtime_qubo


def criticality_row(scenario: str, seed: int, method: str, tasks: list[base.Task], costs, assignment) -> dict[str, Any]:
    critical = [t for t in tasks if t.kind == "critical"]
    critical_hits = sum(1 for t in critical if costs[(t.id, *assignment[t.id])]["deadline_ok"])
    tardiness = 0.0
    for t in critical:
        cost = costs[(t.id, *assignment[t.id])]
        lateness = max(0, cost["completion_slot"] - t.deadline_slot)
        tardiness += t.priority * lateness
    edge_critical = sum(1 for t in critical if assignment[t.id][0].startswith("edge_"))
    return {
        "scenario": scenario,
        "seed": seed,
        "method": method,
        "critical_deadline_success": critical_hits / len(critical) if critical else 1.0,
        "priority_weighted_tardiness": tardiness,
        "critical_edge_rate": edge_critical / len(critical) if critical else 0.0,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    method_rows: list[dict[str, Any]] = []
    criticality_rows: list[dict[str, Any]] = []
    exact_rows: list[dict[str, Any]] = []

    for config_index, config in enumerate(HETEROGENEOUS_CONFIGS):
        label = SCENARIO_LABELS[config["name"]]
        print(f"Running {config['name']} ({label}, {config['seeds']} seeds)")
        for offset in range(config["seeds"]):
            seed = 2_000_000 + config_index * 10_000 + offset
            tasks, feasible, costs, assignments, results, variables, terms, runtime_qubo = run_all_methods_heterogeneous(config, seed)

            best_greedy_cost = min(
                results[m]["total_cost"] for m in ("Greedy arrival", "Greedy cost", "EDF", "Priority-aware")
            )
            arrival_cost = results["Greedy arrival"]["total_cost"]

            exact = None
            if config["tasks"] <= 10:  # exact validation only where tractable (Fase 6: "casos suficientemente pequenos")
                branch = ae.exact_branch_and_bound(tasks, feasible, costs, config, timeout_s=20.0)
                milp = ae.exact_scipy_highs_milp(tasks, feasible, costs, config, timeout_s=20.0)
                if branch["status"] == "OPTIMAL":
                    exact = branch
                    agree = (
                        milp["status"] == "OPTIMAL" and abs(float(branch["cost"]) - float(milp["cost"])) < 1e-6
                    )
                    exact_rows.append(
                        {
                            "scenario": label, "seed": seed, "bnb_status": branch["status"],
                            "milp_status": milp["status"], "exact_cost": branch["cost"],
                            "milp_cost": milp["cost"] if milp["status"] == "OPTIMAL" else "",
                            "bnb_milp_agree": agree,
                            "bnb_runtime_s": branch["runtime_s"], "milp_runtime_s": milp["runtime_s"],
                        }
                    )

            for method, result in results.items():
                gap_to_exact = ae.gap_pct(result["total_cost"], exact["cost"]) if exact is not None else ""
                method_rows.append(
                    {
                        "scenario": label, "seed": seed, "method": method,
                        "tasks": config["tasks"], "slots": config["slots"], "edges": config["edge_count"],
                        "qubo_variables": variables, "qubo_terms_est": terms,
                        "total_cost": result["total_cost"],
                        "deadline_success_rate": result["deadline_success_rate"],
                        "edge_tasks": result["edge_tasks"], "local_tasks": result["local_tasks"], "cloud_tasks": result["cloud_tasks"],
                        "edge_overflow": result["edge_overflow"], "local_overflow": result["local_overflow"],
                        "feasible": result["edge_overflow"] == 0 and result["local_overflow"] == 0,
                        "improvement_vs_arrival_pct": 100.0 * (arrival_cost - result["total_cost"]) / arrival_cost if arrival_cost else 0.0,
                        "improvement_vs_best_greedy_pct": 100.0 * (best_greedy_cost - result["total_cost"]) / best_greedy_cost if best_greedy_cost else 0.0,
                        "gap_to_exact_pct": gap_to_exact,
                        "runtime_s": runtime_qubo if method == "QUBO feasible annealing" else "",
                    }
                )
                criticality_rows.append(criticality_row(label, seed, method, tasks, costs, assignments[method]))

    _write_csv(OUTPUT_DIR / "heterogeneous_method_details.csv", method_rows)
    _write_csv(OUTPUT_DIR / "heterogeneous_criticality.csv", criticality_rows)
    _write_csv(OUTPUT_DIR / "heterogeneous_exact_validation.csv", exact_rows)
    print(f"Wrote {len(method_rows)} method rows, {len(criticality_rows)} criticality rows, {len(exact_rows)} exact-validation rows")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
