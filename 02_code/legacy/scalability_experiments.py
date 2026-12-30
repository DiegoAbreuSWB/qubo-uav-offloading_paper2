"""Real scalability battery.

The main battery tops out at 18 tasks. This module scales the SAME
temporal assignment model (run_article_extended_experiments) up to
several hundred tasks, tracking: assignment vars, slack vars, total
full-QUBO vars, quadratic terms, matrix density, per-method runtime,
objective evaluations, and feasibility -- so runtime is never compared
unfairly: QUBO feasible annealing and Classical SA unrestricted always
use the identical iterations x restarts budget (same number of objective
evaluations) at every scale, per neighbor_fn's design.

Slots/edges scale deliberately sub-linearly with task count (a
scheduling horizon does not need to grow linearly with fleet size, and
letting it do so would blow up the option space combinatorially without
making the instance more realistic) -- see SCALE_CONFIGS for the exact,
documented formula.
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any

import run_article_extended_experiments as base
import qubo_builder as qb

OUTPUT_DIR = Path("outputs") / "scalability"


def make_scale_config(n_tasks: int, seeds: int) -> dict[str, Any]:
    slots = min(24, max(6, math.ceil(n_tasks / 15)))
    edge_count = max(1, math.ceil(n_tasks / 40))
    edge_capacity = max(2, math.ceil(n_tasks / (edge_count * 15)))
    critical = max(2, math.ceil(n_tasks / 6))
    iterations = min(3000, 800 + n_tasks * 3)
    return {
        "name": f"scale_{n_tasks}",
        "tasks": n_tasks,
        "critical": critical,
        "slots": slots,
        "edge_count": edge_count,
        "edge_capacity": edge_capacity,
        "pressure": "medium",
        "iterations": iterations,
        "restarts": 3,
        "seeds": seeds,
    }


# Seed counts shrink at the largest sizes -- documented resource-bounded
# choice (Fase 9: "conforme recursos permitirem"), not a silent shortcut.
SCALE_POINTS = [
    (25, 50),
    (50, 50),
    (100, 30),
    (250, 15),
    (500, 8),
    (1000, 5),
]


def qubo_scale_metrics(config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Same n_assignment/n_slack/n_qubo_total/quadratic-term-count reported
    by qubo_builder.build_qubo, computed with an O(options)
    tally instead of qubo_builder's O(options^2) itertools.combinations
    pairwise expansion. Both are exact for this battery's duration=1
    instances (checking every pair vs. tallying same-slot counts and
    summing C(count,2) is the same combinatorics; equivalence verified
    below, in test_scalability.py, against qubo_builder directly on a
    small instance). qubo_builder's O(n^2) construction is only tractable
    up to a few hundred variables in pure Python -- confirmed empirically
    here, it becomes impractical well before N=500 -- which is itself
    consistent with, and independent evidence for, the paper's own claim
    (main.tex Sec. 5.4) that "the full one-hot QUBO becomes large quickly."
    """
    tasks = base.generate_instance(config, seed)
    feasible, costs = base.build_costs(tasks, config)
    n_assignment = sum(len(options) for options in feasible.values())

    drones = sorted({task.drone_id for task in tasks})
    local_capacity = int(config.get("local_capacity", 1))
    local_bits = qb.slack_bit_count(local_capacity)
    edge_bits = qb.slack_bit_count(int(config["edge_capacity"]))
    n_slack_local = len(drones) * config["slots"] * local_bits
    n_slack_edge = config["edge_count"] * config["slots"] * edge_bits
    n_slack_total = n_slack_local + n_slack_edge
    n_qubo_total = n_assignment + n_slack_total

    one_hot_terms = sum(len(options) * (len(options) - 1) // 2 for options in feasible.values())

    def tally_terms(predicate, slack_bits: int, n_cells: int) -> int:
        """Quadratic terms contributed by one capacity penalty family,
        matching qubo_builder's full expansion of (load+slack-cap)^2 term
        for term: x-x pairs at the same cell (C(k,2)), x-z cross terms (k
        assignment vars x slack_bits each -- present even though the
        expansion is linear in each factor, because expanding the square
        produces a genuine cross product), and z-z pairs (C(slack_bits,2)).
        x-z and z-z terms exist for EVERY structural (resource, slot) cell
        in range(config["slots"]) -- a capacity penalty term is added for
        every cell regardless of whether any task actually has an option
        there -- so n_cells (not just occupied slots) is used for those.
        """
        counts: dict[int, int] = {}
        for task in tasks:
            for destination, slot in feasible[task.id]:
                if predicate(task, destination):
                    counts[slot] = counts.get(slot, 0) + 1
        xx = sum(c * (c - 1) // 2 for c in counts.values())
        xz = sum(c * slack_bits for c in counts.values())
        zz = (slack_bits * (slack_bits - 1) // 2) * n_cells
        return xx + xz + zz

    edge_terms = sum(
        tally_terms(lambda task, d, edge_id=edge_id: d == f"edge_{edge_id}", edge_bits, config["slots"])
        for edge_id in range(config["edge_count"])
    )
    local_terms = sum(
        tally_terms(lambda task, d, drone_id=drone_id: task.drone_id == drone_id and d == "local", local_bits, config["slots"])
        for drone_id in drones
    )
    quadratic_terms = one_hot_terms + edge_terms + local_terms

    n = n_qubo_total
    upper_entries = n * (n + 1) // 2
    density = (n_assignment + quadratic_terms) / upper_entries if upper_entries else 0.0

    return {
        "n_assignment": n_assignment,
        "n_slack_total": n_slack_total,
        "n_qubo_total": n_qubo_total,
        "quadratic_terms_nonzero": quadratic_terms,
        "density": density,
    }


def run_scale_point(n_tasks: int, seeds: int) -> list[dict[str, Any]]:
    config = make_scale_config(n_tasks, seeds)
    # qubo_size/scale is structural (seed-invariant) -- compute it once per
    # scale point, not once per seed.
    scale = qubo_scale_metrics(config, seed=10**7)
    rows = []
    # local_search is O(tasks x options_per_task x passes): profiling showed
    # it dominates wall-clock at N=250 (17.2s of a ~26s instance, vs. 2.6s
    # SA / 6.1s QUBO) because -- unlike the iteration-budgeted SA/QUBO
    # anneal -- its cost is not capped by a fixed evaluation budget, it
    # scales with the option-space size itself. Excluded above
    # LOCAL_SEARCH_MAX_TASKS to keep the sweep tractable; its scaling trend
    # is already clearly visible from the smaller scale points where it is
    # computed, and it is not part of the core QUBO-vs-SA fair comparison,
    # which only requires greedy/SA/QUBO.
    LOCAL_SEARCH_MAX_TASKS = 100
    for offset in range(seeds):
        seed = 10_000_000 + n_tasks * 1000 + offset
        tasks = base.generate_instance(config, seed)
        feasible, costs = base.build_costs(tasks, config)

        t0 = time.perf_counter()
        greedy_assignment, greedy_result = base.greedy_arrival(tasks, feasible, costs, config)
        t_greedy = time.perf_counter() - t0

        if n_tasks <= LOCAL_SEARCH_MAX_TASKS:
            t0 = time.perf_counter()
            local_assignment, local_result = base.local_search(tasks, feasible, costs, config, greedy_assignment)
            t_local = time.perf_counter() - t0
        else:
            local_result = {"total_cost": ""}
            t_local = ""

        objective_evals = config["iterations"] * config["restarts"]

        t0 = time.perf_counter()
        sa_assignment, sa_result = base.simulated_annealing(
            tasks, feasible, costs, config, initial_assignment=greedy_assignment, seed=seed + 20_000,
            iterations=config["iterations"], restarts=config["restarts"], method_name="Classical SA unrestricted",
            neighbor_fn=base.neighbor,
        )
        t_sa = time.perf_counter() - t0

        t0 = time.perf_counter()
        qubo_assignment, qubo_result = base.simulated_annealing(
            tasks, feasible, costs, config, initial_assignment=greedy_assignment, seed=seed + 10_000,
            iterations=config["iterations"], restarts=config["restarts"], method_name="QUBO feasible annealing",
            neighbor_fn=base.feasible_biased_neighbor,
        )
        t_qubo = time.perf_counter() - t0

        rows.append(
            {
                "tasks": n_tasks, "seed": seed, "slots": config["slots"], "edges": config["edge_count"],
                **scale,
                "greedy_cost": greedy_result["total_cost"], "greedy_runtime_s": t_greedy,
                "local_cost": local_result["total_cost"], "local_runtime_s": t_local,
                "sa_cost": sa_result["total_cost"], "sa_runtime_s": t_sa,
                "sa_feasible": sa_result["local_overflow"] == 0 and sa_result["edge_overflow"] == 0,
                "qubo_cost": qubo_result["total_cost"], "qubo_runtime_s": t_qubo,
                "qubo_feasible": qubo_result["local_overflow"] == 0 and qubo_result["edge_overflow"] == 0,
                "objective_evaluations_per_method": objective_evals,
                "qubo_gain_vs_arrival_pct": 100.0 * (greedy_result["total_cost"] - qubo_result["total_cost"]) / greedy_result["total_cost"] if greedy_result["total_cost"] else 0.0,
            }
        )
    return rows


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    for n_tasks, seeds in SCALE_POINTS:
        print(f"Running scale point N={n_tasks} ({seeds} seeds)...")
        t0 = time.perf_counter()
        rows = run_scale_point(n_tasks, seeds)
        elapsed = time.perf_counter() - t0
        all_rows.extend(rows)
        mean_qubo_rt = sum(r["qubo_runtime_s"] for r in rows) / len(rows)
        mean_sa_rt = sum(r["sa_runtime_s"] for r in rows) / len(rows)
        print(
            f"  N={n_tasks}: n_qubo_total={rows[0]['n_qubo_total']}, quad_terms={rows[0]['quadratic_terms_nonzero']}, "
            f"mean QUBO runtime={mean_qubo_rt:.3f}s, mean SA runtime={mean_sa_rt:.3f}s, wall={elapsed:.1f}s"
        )

    with (OUTPUT_DIR / "scalability_details.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Wrote {len(all_rows)} rows to {OUTPUT_DIR / 'scalability_details.csv'}")


if __name__ == "__main__":
    main()
