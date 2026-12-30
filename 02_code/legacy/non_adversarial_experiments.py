"""Non-adversarial scenario generalization.

The main battery (run_article_extended_experiments.CONFIGS) is
deliberately adversarial: every "low"/"normal" task is released at slot 0
(base.generate_instance, line ~ "release_slot=0"), while critical tasks
are released later (release = preferred_slot - 1), so low-priority tasks
can grab edge slots before critical tasks even arrive. That is a valid
and clearly-labeled stress test (main.tex's Contributions bullet already
calls it a "controlled synthetic stress-test generator... without
claiming trace-level generalization"); this module tests whether QUBO's
advantage persists once that specific correlation is removed.

Three transparent, seed-based variants, holding task/slot/edge counts and
p_ij=c_i=1 fixed (isolating "does temporal correlation matter" from the
duration/demand generalization already tested by the heterogeneous
battery):

- RANDOM: release_slot, deadline_slot are independent of task kind/priority.
- UNIFORM: release slots for every kind (critical and normal alike) are
  spread evenly across the horizon, rather than clustered at slot 0 or
  systematically delayed by kind.
- MIXED: half the tasks (chosen uniformly at random per seed) follow the
  original adversarial construction, half follow RANDOM.

BURST-STOCHASTIC (randomized burst position/intensity) is not implemented
here; noted as a documented omission, not a silent gap.
"""

from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path
from typing import Any

import run_article_extended_experiments as base
import additional_experiments as ae

OUTPUT_DIR = Path("outputs") / "non_adversarial"

NON_ADVERSARIAL_CONFIGS = [
    {
        "name": "nonadv_small",
        "variant": "random",
        "tasks": 7,
        "critical": 3,
        "slots": 4,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "medium",
        "iterations": 1000,
        "restarts": 3,
        "seeds": 50,
    },
    {
        "name": "nonadv_medium",
        "variant": "random",
        "tasks": 12,
        "critical": 4,
        "slots": 5,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "medium",
        "iterations": 1400,
        "restarts": 3,
        "seeds": 50,
    },
    {
        "name": "uniform_small",
        "variant": "uniform",
        "tasks": 7,
        "critical": 3,
        "slots": 4,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "medium",
        "iterations": 1000,
        "restarts": 3,
        "seeds": 50,
    },
    {
        "name": "uniform_medium",
        "variant": "uniform",
        "tasks": 12,
        "critical": 4,
        "slots": 5,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "medium",
        "iterations": 1400,
        "restarts": 3,
        "seeds": 50,
    },
    {
        "name": "mixed_small",
        "variant": "mixed",
        "tasks": 7,
        "critical": 3,
        "slots": 4,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "medium",
        "iterations": 1000,
        "restarts": 3,
        "seeds": 50,
    },
    {
        "name": "mixed_medium",
        "variant": "mixed",
        "tasks": 12,
        "critical": 4,
        "slots": 5,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "medium",
        "iterations": 1400,
        "restarts": 3,
        "seeds": 50,
    },
]

SCENARIO_LABELS = {
    "nonadv_small": "RANDOM-S", "nonadv_medium": "RANDOM-M",
    "uniform_small": "UNIFORM-S", "uniform_medium": "UNIFORM-M",
    "mixed_small": "MIXED-S", "mixed_medium": "MIXED-M",
}


def _make_task(task_id: int, idx: int, kind: str, drones: int, edge_count: int, release: int, deadline: int, preferred_slot: int, rng: random.Random) -> base.Task:
    priority = 8.0 + rng.random() * 3.0 if kind == "critical" else (2.0 if kind == "normal" else 1.0)
    return base.Task(
        id=task_id, label=f"{kind}_{idx}", drone_id=idx % drones, release_slot=release, deadline_slot=deadline,
        priority=priority, kind=kind, preferred_edge_slot=min(max(preferred_slot, 0), 9999), preferred_edge=idx % edge_count,
    )


def _kinds_for(config: dict[str, Any]) -> list[str]:
    total_tasks = int(config["tasks"])
    critical_tasks = int(config["critical"])
    normal_tasks = max(0, total_tasks - critical_tasks)
    low_count = normal_tasks - normal_tasks // 2
    normal_count = normal_tasks // 2
    return ["critical"] * critical_tasks + ["low"] * low_count + ["normal"] * normal_count


def generate_random_instance(config: dict[str, Any], seed: int) -> list[base.Task]:
    rng = random.Random(seed)
    slots = int(config["slots"])
    drones = max(3, min(int(config["tasks"]), math.ceil(int(config["tasks"]) / 2)))
    kinds = _kinds_for(config)
    rng.shuffle(kinds)  # arrival order is no longer determined by kind
    tasks = []
    for idx, kind in enumerate(kinds):
        release = rng.randint(0, max(0, slots - 2))
        deadline = min(slots, release + rng.randint(1, max(1, slots - release)))
        preferred_slot = rng.randint(release, slots - 1)
        tasks.append(_make_task(idx, idx, kind, drones, int(config["edge_count"]), release, deadline, preferred_slot, rng))
    return tasks


def generate_uniform_instance(config: dict[str, Any], seed: int) -> list[base.Task]:
    rng = random.Random(seed)
    slots = int(config["slots"])
    total_tasks = int(config["tasks"])
    drones = max(3, min(total_tasks, math.ceil(total_tasks / 2)))
    kinds = _kinds_for(config)
    rng.shuffle(kinds)
    tasks = []
    for idx, kind in enumerate(kinds):
        # spread releases evenly across the horizon regardless of kind, so
        # critical and non-critical tasks are interleaved in arrival order.
        release = (idx * max(1, slots - 1)) // max(1, total_tasks - 1) if total_tasks > 1 else 0
        release = min(release, max(0, slots - 1))
        deadline = min(slots, release + max(1, slots - release))
        preferred_slot = min(slots - 1, release + rng.randint(0, max(0, slots - 1 - release)))
        tasks.append(_make_task(idx, idx, kind, drones, int(config["edge_count"]), release, deadline, preferred_slot, rng))
    return tasks


def generate_mixed_instance(config: dict[str, Any], seed: int) -> list[base.Task]:
    rng = random.Random(seed)
    adversarial = base.generate_instance(config, seed)
    random_variant = generate_random_instance(config, seed + 500_000)
    tasks = []
    for idx, (adv_task, rand_task) in enumerate(zip(adversarial, random_variant)):
        use_random = rng.random() < 0.5
        source = rand_task if use_random else adv_task
        tasks.append(
            base.Task(
                id=idx, label=source.label, drone_id=idx % max(3, math.ceil(len(adversarial) / 2)),
                release_slot=source.release_slot, deadline_slot=source.deadline_slot, priority=source.priority,
                kind=source.kind, preferred_edge_slot=source.preferred_edge_slot, preferred_edge=source.preferred_edge,
            )
        )
    return tasks


GENERATORS = {"random": generate_random_instance, "uniform": generate_uniform_instance, "mixed": generate_mixed_instance}


def build_instance(config: dict[str, Any], seed: int):
    tasks = GENERATORS[config["variant"]](config, seed)
    feasible, costs = base.build_costs(tasks, config)  # p_ij=c_i=1, same cost model as the main battery
    return tasks, feasible, costs


def run_all_methods(config: dict[str, Any], seed: int):
    tasks, feasible, costs = build_instance(config, seed)
    variables, terms = base.qubo_size(tasks, feasible, costs, config)
    assignments: dict[str, dict[int, tuple[str, int]]] = {}
    results: dict[str, dict[str, Any]] = {}
    for fn in (base.greedy_arrival, base.greedy_cost, base.edf, base.priority_aware):
        assignment, result = fn(tasks, feasible, costs, config)
        assignments[result["method"]] = assignment
        results[result["method"]] = result
    best_greedy_method = min(("Greedy arrival", "Greedy cost", "EDF", "Priority-aware"), key=lambda m: results[m]["total_cost"])
    best_greedy_assignment = assignments[best_greedy_method]
    local_assignment, local_result = base.local_search(tasks, feasible, costs, config, best_greedy_assignment)
    assignments["Local search"] = local_assignment
    results["Local search"] = local_result
    sa_assignment, sa_result = base.simulated_annealing(
        tasks, feasible, costs, config, initial_assignment=best_greedy_assignment, seed=seed + 20_000,
        iterations=config["iterations"], restarts=config["restarts"], method_name="Classical SA unrestricted", neighbor_fn=base.neighbor,
    )
    assignments["Classical SA unrestricted"] = sa_assignment
    results["Classical SA unrestricted"] = sa_result
    start = time.perf_counter()
    qubo_assignment, qubo_result = base.simulated_annealing(
        tasks, feasible, costs, config, initial_assignment=best_greedy_assignment, seed=seed + 10_000,
        iterations=config["iterations"], restarts=config["restarts"], method_name="QUBO feasible annealing", neighbor_fn=base.feasible_biased_neighbor,
    )
    runtime_qubo = time.perf_counter() - start
    assignments["QUBO feasible annealing"] = qubo_assignment
    results["QUBO feasible annealing"] = qubo_result

    exact = None
    if config["tasks"] <= 8:
        branch = ae.exact_branch_and_bound(tasks, feasible, costs, config, timeout_s=15.0)
        if branch["status"] == "OPTIMAL":
            exact = branch
    return tasks, feasible, costs, assignments, results, variables, terms, runtime_qubo, exact


def run_non_adversarial_statistical_tests(method_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Computes data/non_adversarial_statistical_tests.csv from method_rows,
    so every number here traces to this function rather than a stale or
    manually-edited file. Mirrors
    additional_experiments.run_cloud_relief_statistical_tests's methodology
    (bootstrap CI, Shapiro, Wilcoxon, paired t, rank-biserial, Holm-
    Bonferroni across the whole family)."""
    scenarios = sorted({row["scenario"] for row in method_rows})
    raw_test_rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        for baseline_method in (ae.SA, ae.LOCAL, ae.PRIORITY, ae.ARRIVAL):
            lookup: dict[tuple[int, str], float] = {}
            for row in method_rows:
                if row["scenario"] != scenario:
                    continue
                lookup[(int(row["seed"]), row["method"])] = float(row["total_cost"])
            seeds = sorted({seed for seed, method in lookup if method in (ae.QUBO, baseline_method)})
            qubo_values = [lookup[(s, ae.QUBO)] for s in seeds if (s, ae.QUBO) in lookup and (s, baseline_method) in lookup]
            baseline_values = [lookup[(s, baseline_method)] for s in seeds if (s, ae.QUBO) in lookup and (s, baseline_method) in lookup]
            if not qubo_values:
                continue
            diffs = [q - b for q, b in zip(qubo_values, baseline_values)]
            ci_low, ci_high = ae.bootstrap_mean_ci(diffs)
            raw_test_rows.append(
                {
                    "scenario": scenario,
                    "comparison": f"QUBO vs {baseline_method}",
                    "baseline_method": baseline_method,
                    "n": len(diffs),
                    "mean_cost_qubo": ae.mean(qubo_values),
                    "mean_cost_baseline": ae.mean(baseline_values),
                    "mean_diff_qubo_minus_baseline": ae.mean(diffs),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "shapiro_p": ae.shapiro_pvalue(diffs),
                    "wilcoxon_p_raw": ae.wilcoxon_pvalue(diffs),
                    "paired_t_p_raw": ae.paired_t_pvalue(diffs),
                    "wilcoxon_p_corrected": "",
                    "effect_size": ae.rank_biserial_effect(diffs),
                    "winner": "",
                }
            )
    corrected = ae.holm_bonferroni([float(row["wilcoxon_p_raw"]) for row in raw_test_rows])
    for row, p_corr in zip(raw_test_rows, corrected):
        row["wilcoxon_p_corrected"] = p_corr
        row["winner"] = ae.classify_winner(
            float(row["mean_diff_qubo_minus_baseline"]), p_corr, float(row["ci95_low"]), float(row["ci95_high"])
        )
    with (Path("data") / "non_adversarial_statistical_tests.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(raw_test_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_test_rows)
    return raw_test_rows


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    method_rows: list[dict[str, Any]] = []
    for config_index, config in enumerate(NON_ADVERSARIAL_CONFIGS):
        label = SCENARIO_LABELS[config["name"]]
        print(f"Running {config['name']} ({label}, variant={config['variant']}, {config['seeds']} seeds)")
        for offset in range(config["seeds"]):
            seed = 3_000_000 + config_index * 10_000 + offset
            tasks, feasible, costs, assignments, results, variables, terms, runtime_qubo, exact = run_all_methods(config, seed)
            arrival_cost = results["Greedy arrival"]["total_cost"]
            best_greedy_cost = min(results[m]["total_cost"] for m in ("Greedy arrival", "Greedy cost", "EDF", "Priority-aware"))
            for method, result in results.items():
                method_rows.append(
                    {
                        "scenario": label, "variant": config["variant"], "seed": seed, "method": method,
                        "tasks": config["tasks"], "slots": config["slots"],
                        "total_cost": result["total_cost"],
                        "deadline_success_rate": result["deadline_success_rate"],
                        "edge_tasks": result["edge_tasks"], "local_tasks": result["local_tasks"], "cloud_tasks": result["cloud_tasks"],
                        "feasible": result["edge_overflow"] == 0 and result["local_overflow"] == 0,
                        "improvement_vs_arrival_pct": 100.0 * (arrival_cost - result["total_cost"]) / arrival_cost if arrival_cost else 0.0,
                        "improvement_vs_best_greedy_pct": 100.0 * (best_greedy_cost - result["total_cost"]) / best_greedy_cost if best_greedy_cost else 0.0,
                        "gap_to_exact_pct": ae.gap_pct(result["total_cost"], exact["cost"]) if exact is not None else "",
                        "runtime_s": runtime_qubo if method == "QUBO feasible annealing" else "",
                    }
                )
    with (OUTPUT_DIR / "non_adversarial_method_details.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(method_rows[0].keys()))
        writer.writeheader()
        writer.writerows(method_rows)
    print(f"Wrote {len(method_rows)} rows")
    stats_rows = run_non_adversarial_statistical_tests(method_rows)
    print(f"Wrote {len(stats_rows)} statistical test rows")


if __name__ == "__main__":
    main()
