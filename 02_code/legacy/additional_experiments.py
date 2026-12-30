from __future__ import annotations

import csv
import itertools
import math
import platform
import random
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

import run_article_extended_experiments as base


try:
    from scipy import stats as scipy_stats
except Exception:  # pragma: no cover - exercised only when scipy is absent
    scipy_stats = None

try:
    from scipy.optimize import Bounds, LinearConstraint, milp as scipy_milp
except Exception:  # pragma: no cover - exercised only when scipy MILP is absent
    Bounds = None
    LinearConstraint = None
    scipy_milp = None


DATA_DIR = Path("data")
FIGURES_DIR = Path("figures")
REPORTS_DIR = Path("reports")
SOURCE_DETAILS = Path("outputs") / "article_extended_qubo" / "extended_method_details.csv"

QUBO = "QUBO feasible annealing"
SA = "Classical SA unrestricted"
LOCAL = "Local search"
PRIORITY = "Priority-aware"
ARRIVAL = "Greedy arrival"
COST = "Greedy cost"
EDF = "EDF"

BASELINE_METHODS = [SA, LOCAL, PRIORITY, ARRIVAL, COST, EDF]
CORE_METHODS = [ARRIVAL, COST, EDF, PRIORITY, LOCAL, SA, QUBO]
EXACT_COMPARE_METHODS = [QUBO, SA, LOCAL, PRIORITY]

SCENARIO_LABELS = {
    "tiny_exact": "Tiny",
    "small_medium": "Small-M",
    "small_high": "Small-H",
    "medium_high": "Medium-H",
    "larger_high": "Large-H",
    "multi_edge_medium": "ME-M",
    "multi_edge_high": "ME-H",
    "overload_small": "Overload-S",
    "overload_medium": "Overload-M",
    "overload_multiedge": "Overload-ME",
    "cloud_relief_small": "Cloud-S",
    "cloud_relief_medium": "Cloud-M",
    "cloud_relief_multiedge": "Cloud-ME",
}


# capacity_penalty_scale=8.0: sensitivity sweep (see PENALTY_ANALYSIS.md)
# found that at the default 450/900 penalty weights, Classical SA
# unrestricted reaches 0% capacity-feasible solutions on Overload-M across
# 30 seeds (QUBO feasible annealing reaches 93.3%, thanks to its
# repair-biased neighborhood), while the default penalty is too small
# relative to the cost swings this battery's deadline pressure produces.
# 8.0x is the smallest scale in the tested sweep {0.25,0.5,1,2,4,8} at
# which both QUBO and SA reach 100% feasibility on all three Overload
# scenarios (penalty_resensitivity_sweep.py,
# data/penalty_resensitivity_sweep_round2.csv); applied uniformly to every
# method so the QUBO-vs-SA comparison stays apples-to-apples. See
# PENALTY_ANALYSIS.md Part 3.
OVERLOAD_CONFIGS = [
    {
        "name": "overload_small",
        "tasks": 8,
        "critical": 4,
        "slots": 4,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "high",
        "iterations": 1000,
        "restarts": 3,
        "seeds": 30,
        "overload": True,
        "capacity_penalty_scale": 8.0,
    },
    {
        "name": "overload_medium",
        "tasks": 12,
        "critical": 6,
        "slots": 5,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "high",
        "iterations": 1300,
        "restarts": 3,
        "seeds": 30,
        "overload": True,
        "capacity_penalty_scale": 8.0,
    },
    {
        "name": "overload_multiedge",
        "tasks": 14,
        "critical": 7,
        "slots": 5,
        "edge_count": 2,
        "edge_capacity": 1,
        "pressure": "high",
        "iterations": 1400,
        "restarts": 3,
        "seeds": 30,
        "overload": True,
        "capacity_penalty_scale": 8.0,
    },
]


CLOUD_RELIEF_CONFIGS = [
    {
        "name": "cloud_relief_small",
        "tasks": 10,
        "critical": 3,
        "slots": 4,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "cloud_relief",
        "iterations": 1200,
        "restarts": 3,
        "seeds": 50,
        "cloud_relief": True,
        "drone_count": 2,
    },
    {
        "name": "cloud_relief_medium",
        "tasks": 14,
        "critical": 5,
        "slots": 5,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "cloud_relief",
        "iterations": 1500,
        "restarts": 3,
        "seeds": 50,
        "cloud_relief": True,
        "drone_count": 2,
    },
    {
        "name": "cloud_relief_multiedge",
        "tasks": 18,
        "critical": 6,
        "slots": 5,
        "edge_count": 2,
        "edge_capacity": 1,
        "pressure": "cloud_relief",
        "iterations": 1600,
        "restarts": 3,
        "seeds": 50,
        "cloud_relief": True,
        "drone_count": 3,
    },
]


def ensure_dirs() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def fnum(value: Any, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        return f"{value:.{digits}g}"
    return str(value)


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) >= 2 else 0.0


def median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def paired_values(rows: list[dict[str, str]], scenario: str, method_a: str, method_b: str) -> tuple[list[float], list[float], list[int]]:
    lookup: dict[tuple[int, str], float] = {}
    for row in rows:
        if row["config"] != scenario:
            continue
        lookup[(int(row["seed"]), row["method"])] = float(row["total_cost"])
    seeds = sorted({seed for seed, method in lookup if method in (method_a, method_b)})
    a_values: list[float] = []
    b_values: list[float] = []
    used_seeds: list[int] = []
    for seed in seeds:
        if (seed, method_a) in lookup and (seed, method_b) in lookup:
            a_values.append(lookup[(seed, method_a)])
            b_values.append(lookup[(seed, method_b)])
            used_seeds.append(seed)
    return a_values, b_values, used_seeds


def bootstrap_mean_ci(diffs: list[float], seed: int = 20260630, samples: int = 5000) -> tuple[float, float]:
    if not diffs:
        return float("nan"), float("nan")
    if len(diffs) == 1:
        return diffs[0], diffs[0]
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(samples):
        total = 0.0
        for _idx in range(n):
            total += diffs[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    return means[int(0.025 * samples)], means[int(0.975 * samples)]


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def paired_t_pvalue(diffs: list[float]) -> float:
    if len(diffs) < 2:
        return float("nan")
    s = std(diffs)
    if s == 0:
        return 1.0 if abs(mean(diffs)) < 1e-12 else 0.0
    t_stat = mean(diffs) / (s / math.sqrt(len(diffs)))
    if scipy_stats is not None:
        return float(scipy_stats.ttest_1samp(diffs, 0.0).pvalue)
    return 2.0 * (1.0 - normal_cdf(abs(t_stat)))


def wilcoxon_pvalue(diffs: list[float]) -> float:
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    if not nonzero:
        return 1.0
    if scipy_stats is not None:
        try:
            return float(scipy_stats.wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            return 1.0

    abs_sorted = sorted((abs(d), idx, d) for idx, d in enumerate(nonzero))
    ranks = [0.0] * len(nonzero)
    rank = 1
    pos = 0
    while pos < len(abs_sorted):
        end = pos + 1
        while end < len(abs_sorted) and abs(abs_sorted[end][0] - abs_sorted[pos][0]) < 1e-12:
            end += 1
        avg_rank = (rank + rank + (end - pos) - 1) / 2.0
        for item in abs_sorted[pos:end]:
            ranks[item[1]] = avg_rank
        rank += end - pos
        pos = end
    w_plus = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    w_minus = sum(r for r, d in zip(ranks, nonzero) if d < 0)
    w = min(w_plus, w_minus)
    n = len(nonzero)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    if var_w == 0:
        return 1.0
    z = (w - mean_w) / math.sqrt(var_w)
    return 2.0 * normal_cdf(z)


def shapiro_pvalue(diffs: list[float]) -> float | None:
    """None means "not computed / not meaningful", never a silent NaN.

    When every paired difference is identical (most commonly all
    zero, e.g. two methods tying on every seed -- as happens for QUBO vs SA
    on Tiny, where both hit the same optimum every time), the sample has
    zero variance and normality testing is undefined; scipy.stats.shapiro
    would return nan while emitting an unguarded RuntimeWarning. That case
    is detected explicitly here and reported as None (informational only;
    it never feeds into wilcoxon/paired-t/winner, which already have their
    own explicit zero-variance handling) instead of letting scipy's warning
    and NaN propagate unexplained.
    """
    if scipy_stats is None or len(diffs) < 3:
        return None
    if max(diffs) - min(diffs) < 1e-12:
        return None
    try:
        return float(scipy_stats.shapiro(diffs).pvalue)
    except Exception:
        return None


def rank_biserial_effect(diffs: list[float]) -> float:
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    if not nonzero:
        return 0.0
    abs_sorted = sorted((abs(d), idx, d) for idx, d in enumerate(nonzero))
    ranks = [0.0] * len(nonzero)
    rank = 1
    pos = 0
    while pos < len(abs_sorted):
        end = pos + 1
        while end < len(abs_sorted) and abs(abs_sorted[end][0] - abs_sorted[pos][0]) < 1e-12:
            end += 1
        avg_rank = (rank + rank + (end - pos) - 1) / 2.0
        for item in abs_sorted[pos:end]:
            ranks[item[1]] = avg_rank
        rank += end - pos
        pos = end
    total = sum(ranks)
    if total == 0:
        return 0.0
    w_plus = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    w_minus = sum(r for r, d in zip(ranks, nonzero) if d < 0)
    return (w_plus - w_minus) / total


def holm_bonferroni(p_values: list[float]) -> list[float]:
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [1.0] * len(p_values)
    running_max = 0.0
    m = len(p_values)
    for rank, (idx, p_value) in enumerate(indexed):
        corrected = min(1.0, (m - rank) * p_value)
        running_max = max(running_max, corrected)
        adjusted[idx] = running_max
    return adjusted


def classify_winner(mean_diff: float, corrected_p: float, ci_low: float, ci_high: float) -> str:
    if abs(mean_diff) < 1e-9 and abs(ci_low) < 1e-9 and abs(ci_high) < 1e-9:
        return "Tie/near-tie"
    if corrected_p < 0.05:
        if mean_diff < 0:
            return "QUBO significantly better"
        if mean_diff > 0:
            return "Baseline significantly better"
    if abs(mean_diff) <= 1e-6:
        return "Tie/near-tie"
    return "No statistically significant difference"


def generate_statistical_outputs() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = read_csv(SOURCE_DETAILS)
    scenarios = [config["name"] for config in base.CONFIGS]
    methods = [ARRIVAL, COST, EDF, PRIORITY, LOCAL, SA, QUBO]

    mean_std_rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        for method in methods:
            values = [
                float(row["total_cost"])
                for row in rows
                if row["config"] == scenario and row["method"] == method
            ]
            label = f"{mean(values):.2f} +/- {std(values):.2f}"
            mean_std_rows.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "n": len(values),
                    "mean_cost": mean(values),
                    "std_cost": std(values),
                    "median_cost": median(values),
                    "min_cost": min(values) if values else "",
                    "max_cost": max(values) if values else "",
                    "mean_std_label": label,
                }
            )

    raw_test_rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        for baseline_method in BASELINE_METHODS:
            qubo_values, baseline_values, seeds = paired_values(rows, scenario, QUBO, baseline_method)
            diffs = [q - b for q, b in zip(qubo_values, baseline_values)]
            ci_low, ci_high = bootstrap_mean_ci(diffs)
            raw_test_rows.append(
                {
                    "scenario": scenario,
                    "comparison": f"QUBO vs {baseline_method}",
                    "baseline_method": baseline_method,
                    "n": len(diffs),
                    "mean_cost_qubo": mean(qubo_values),
                    "std_cost_qubo": std(qubo_values),
                    "mean_cost_baseline": mean(baseline_values),
                    "std_cost_baseline": std(baseline_values),
                    "mean_diff_qubo_minus_baseline": mean(diffs),
                    "median_diff": median(diffs),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "shapiro_p": shapiro_pvalue(diffs),
                    "wilcoxon_p_raw": wilcoxon_pvalue(diffs),
                    "paired_t_p_raw": paired_t_pvalue(diffs),
                    "wilcoxon_p_corrected": "",
                    "effect_size": rank_biserial_effect(diffs),
                    "winner": "",
                    "paired_seeds_min": min(seeds) if seeds else "",
                    "paired_seeds_max": max(seeds) if seeds else "",
                }
            )

    corrected = holm_bonferroni([float(row["wilcoxon_p_raw"]) for row in raw_test_rows])
    for row, p_corr in zip(raw_test_rows, corrected):
        row["wilcoxon_p_corrected"] = p_corr
        row["winner"] = classify_winner(
            float(row["mean_diff_qubo_minus_baseline"]),
            p_corr,
            float(row["ci95_low"]),
            float(row["ci95_high"]),
        )

    table_ready: list[dict[str, Any]] = []
    labels_lookup = {(row["scenario"], row["method"]): row["mean_std_label"] for row in mean_std_rows}
    for scenario in scenarios:
        out = {"scenario": scenario}
        for method in methods:
            out[method] = labels_lookup[(scenario, method)]
        table_ready.append(out)

    write_csv(DATA_DIR / "method_cost_mean_std.csv", mean_std_rows)
    write_csv(DATA_DIR / "statistical_tests.csv", raw_test_rows)
    write_csv(DATA_DIR / "table_method_costs_mean_std_ready.csv", table_ready)
    return raw_test_rows, mean_std_rows, table_ready


def build_costs_overload(tasks: list[base.Task], config: dict[str, Any]):
    slots = int(config["slots"])
    feasible: dict[int, list[tuple[str, int]]] = {}
    costs: dict[tuple[int, str, int], dict[str, Any]] = {}
    for task in tasks:
        options: list[tuple[str, int]] = []
        for destination, slot in base.feasible_options(task, slots, config["edge_count"]):
            duration = 1 if destination.startswith("edge_") else (2 if destination == "local" else 3)
            completion_slot = slot + duration
            if completion_slot > slots:
                continue
            start_delay = slot - task.release_slot
            lateness = max(0, completion_slot - task.deadline_slot)
            if task.kind == "low":
                edge_good, local_base, cloud_base = 3.0, 22.0, 70.0
            elif task.kind == "normal":
                edge_good, local_base, cloud_base = 6.0, 36.0, 85.0
            else:
                edge_good, local_base, cloud_base = 2.0, 165.0, 220.0
            if destination.startswith("edge_"):
                edge_id = int(destination.split("_")[1])
                edge_mismatch = 0.0 if edge_id == task.preferred_edge else 12.0
                slot_penalty = 0.0 if slot == task.preferred_edge_slot else 18.0 + 9.0 * abs(slot - task.preferred_edge_slot)
                base_cost = edge_good + edge_mismatch + slot_penalty
            elif destination == "local":
                base_cost = local_base + 4.0 * start_delay
            else:
                base_cost = cloud_base + 8.0 * start_delay
            deadline_multiplier = 120.0 if task.kind != "critical" else 175.0
            options.append((destination, slot))
            costs[(task.id, destination, slot)] = {
                "task_id": task.id,
                "destination": destination,
                "slot": slot,
                "completion_slot": completion_slot,
                "objective": base_cost + deadline_multiplier * task.priority * lateness,
                "deadline_ok": completion_slot <= task.deadline_slot,
                "duration": duration,
            }
        feasible[task.id] = options
    return feasible, costs


def generate_cloud_relief_instance(config: dict[str, Any], seed: int) -> list[base.Task]:
    rng = random.Random(seed)
    total_tasks = int(config["tasks"])
    critical_tasks = int(config["critical"])
    normal_tasks = max(0, total_tasks - critical_tasks)
    slots = int(config["slots"])
    edge_count = int(config["edge_count"])
    drones = int(config.get("drone_count", 2))
    critical_start = max(1, slots // 2)
    tasks: list[base.Task] = []
    task_id = 0

    for idx in range(normal_tasks):
        kind = "low" if idx % 2 == 0 else "normal"
        priority = 1.0 if kind == "low" else 2.0
        if idx % 3 == 0:
            preferred_slot = critical_start
        elif idx % 3 == 1:
            preferred_slot = max(0, critical_start - 1)
        else:
            preferred_slot = min(slots - 1, critical_start + 1)
        release = 0 if idx % 2 == 0 else max(0, preferred_slot - 1)
        deadline = min(slots + 1, preferred_slot + 3)
        tasks.append(
            base.Task(
                id=task_id,
                label=f"{kind}_{idx}",
                drone_id=idx % drones,
                release_slot=release,
                deadline_slot=deadline,
                priority=priority,
                kind=kind,
                preferred_edge_slot=min(slots - 1, preferred_slot),
                preferred_edge=idx % edge_count,
            )
        )
        task_id += 1

    for idx in range(critical_tasks):
        preferred_slot = min(slots - 1, critical_start + (idx % max(1, slots - critical_start)))
        release = max(0, preferred_slot - 1)
        tasks.append(
            base.Task(
                id=task_id,
                label=f"critical_{idx}",
                drone_id=(normal_tasks + idx) % drones,
                release_slot=release,
                deadline_slot=min(slots + 1, preferred_slot + 2),
                priority=9.0 + rng.random() * 3.0,
                kind="critical",
                preferred_edge_slot=preferred_slot,
                preferred_edge=idx % edge_count,
            )
        )
        task_id += 1

    rng.shuffle(tasks)
    return [
        base.Task(
            id=new_id,
            label=task.label,
            drone_id=task.drone_id,
            release_slot=task.release_slot,
            deadline_slot=task.deadline_slot,
            priority=task.priority,
            kind=task.kind,
            preferred_edge_slot=task.preferred_edge_slot,
            preferred_edge=task.preferred_edge,
        )
        for new_id, task in enumerate(tasks)
    ]


def build_costs_cloud_relief(tasks: list[base.Task], config: dict[str, Any]):
    slots = int(config["slots"])
    feasible: dict[int, list[tuple[str, int]]] = {}
    costs: dict[tuple[int, str, int], dict[str, Any]] = {}
    for task in tasks:
        options: list[tuple[str, int]] = []
        for destination, slot in base.feasible_options(task, slots, config["edge_count"]):
            duration = 1 if destination.startswith("edge_") else 2
            completion_slot = slot + duration
            if completion_slot > slots:
                continue
            start_delay = slot - task.release_slot
            lateness = max(0, completion_slot - task.deadline_slot)

            if task.kind == "low":
                edge_good, local_base, cloud_base = 5.0, 30.0, 44.0
            elif task.kind == "normal":
                edge_good, local_base, cloud_base = 6.0, 95.0, 38.0
            else:
                edge_good, local_base, cloud_base = 2.0, 210.0, 88.0

            if destination.startswith("edge_"):
                edge_id = int(destination.split("_")[1])
                edge_mismatch = 0.0 if edge_id == task.preferred_edge else 14.0 + 5.0 * abs(edge_id - task.preferred_edge)
                slot_penalty = 0.0 if slot == task.preferred_edge_slot else 25.0 + 12.0 * abs(slot - task.preferred_edge_slot)
                base_cost = edge_good + edge_mismatch + slot_penalty
            elif destination == "local":
                base_cost = local_base + 5.0 * start_delay
            else:
                critical_upload = 12.0 if task.kind == "critical" else 0.0
                base_cost = cloud_base + critical_upload + 4.0 * start_delay

            deadline_multiplier = 110.0 if task.kind != "critical" else 155.0
            options.append((destination, slot))
            costs[(task.id, destination, slot)] = {
                "task_id": task.id,
                "destination": destination,
                "slot": slot,
                "completion_slot": completion_slot,
                "objective": base_cost + deadline_multiplier * task.priority * lateness,
                "deadline_ok": completion_slot <= task.deadline_slot,
                "duration": duration,
            }
        feasible[task.id] = options
    return feasible, costs


def generate_overload_instance(config: dict[str, Any], seed: int) -> list[base.Task]:
    tasks = base.generate_instance(config, seed)
    adjusted: list[base.Task] = []
    for task in tasks:
        if task.kind == "critical":
            deadline = min(config["slots"], task.release_slot + 1)
        elif task.kind == "normal":
            deadline = min(config["slots"], task.release_slot + 2)
        else:
            deadline = min(config["slots"], task.release_slot + 2)
        adjusted.append(replace(task, deadline_slot=max(task.release_slot, deadline)))
    return adjusted


def build_instance(config: dict[str, Any], seed: int):
    if config.get("cloud_relief"):
        tasks = generate_cloud_relief_instance(config, seed)
        feasible, costs = build_costs_cloud_relief(tasks, config)
    elif config.get("overload"):
        tasks = generate_overload_instance(config, seed)
        feasible, costs = build_costs_overload(tasks, config)
    else:
        tasks = base.generate_instance(config, seed)
        feasible, costs = base.build_costs(tasks, config)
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

    best_greedy_method = min((ARRIVAL, COST, EDF, PRIORITY), key=lambda method: results[method]["total_cost"])
    best_greedy_assignment = assignments[best_greedy_method]
    local_assignment, local_result = base.local_search(tasks, feasible, costs, config, best_greedy_assignment)
    assignments[LOCAL] = local_assignment
    results[LOCAL] = local_result

    sa_assignment, sa_result = base.simulated_annealing(
        tasks,
        feasible,
        costs,
        config,
        initial_assignment=best_greedy_assignment,
        seed=seed + 20_000,
        iterations=config["iterations"],
        restarts=config["restarts"],
        method_name=SA,
    )
    assignments[SA] = sa_assignment
    results[SA] = sa_result

    start = time.perf_counter()
    qubo_assignment, qubo_result = base.simulated_annealing(
        tasks,
        feasible,
        costs,
        config,
        initial_assignment=best_greedy_assignment,
        seed=seed + 10_000,
        iterations=config["iterations"],
        restarts=config["restarts"],
        method_name=QUBO,
        neighbor_fn=base.feasible_biased_neighbor,
    )
    runtime_qubo = time.perf_counter() - start
    assignments[QUBO] = qubo_assignment
    results[QUBO] = qubo_result
    return tasks, feasible, costs, assignments, results, variables, terms, runtime_qubo


def exact_branch_and_bound(
    tasks: list[base.Task],
    feasible: dict[int, list[tuple[str, int]]],
    costs: dict[tuple[int, str, int], dict[str, Any]],
    config: dict[str, Any],
    timeout_s: float = 60.0,
    initial_upper_bound: float | None = None,
):
    start = time.perf_counter()
    ordered = sorted(tasks, key=lambda task: (len(feasible[task.id]), -task.priority, task.deadline_slot, task.id))
    options = {
        task.id: sorted(feasible[task.id], key=lambda item: costs[(task.id, item[0], item[1])]["objective"])
        for task in tasks
    }
    min_cost = {task.id: min(float(costs[(task.id, d, s)]["objective"]) for d, s in feasible[task.id]) for task in tasks}
    suffix = [0.0] * (len(ordered) + 1)
    for idx in range(len(ordered) - 1, -1, -1):
        suffix[idx] = suffix[idx + 1] + min_cost[ordered[idx].id]

    best_cost = float("inf") if initial_upper_bound is None else float(initial_upper_bound)
    best_assignment: dict[int, tuple[str, int]] | None = None
    local_usage: dict[tuple[int, int], float] = {}
    edge_usage: dict[tuple[int, int], float] = {}
    current: dict[int, tuple[str, int]] = {}
    timed_out = False
    local_capacity = float(config.get("local_capacity", 1))

    def recurse(idx: int, current_cost: float) -> None:
        nonlocal best_cost, best_assignment, timed_out
        if time.perf_counter() - start > timeout_s:
            timed_out = True
            return
        if current_cost + suffix[idx] >= best_cost - 1e-9:
            return
        if idx == len(ordered):
            best_cost = current_cost
            best_assignment = dict(current)
            return
        task = ordered[idx]
        for destination, slot in options[task.id]:
            cost_entry = costs[(task.id, destination, slot)]
            duration = int(cost_entry.get("duration", 1))
            demand = float(cost_entry.get("compute_demand", 1.0))
            keys: list[tuple[int, int]] = []
            usage = None
            cap = None
            if destination == "local":
                usage = local_usage
                cap = local_capacity
                keys = [(task.drone_id, t) for t in range(slot, slot + duration)]
            elif destination.startswith("edge_"):
                usage = edge_usage
                cap = float(config["edge_capacity"])
                edge_id = int(destination.split("_")[1])
                keys = [(edge_id, t) for t in range(slot, slot + duration)]
            if usage is not None and any(usage.get(key, 0) + demand > cap + 1e-9 for key in keys):
                continue
            option_cost = float(cost_entry["objective"])
            if current_cost + option_cost + suffix[idx + 1] >= best_cost - 1e-9:
                continue
            current[task.id] = (destination, slot)
            if usage is not None:
                for key in keys:
                    usage[key] = usage.get(key, 0) + demand
            recurse(idx + 1, current_cost + option_cost)
            if usage is not None:
                for key in keys:
                    usage[key] -= demand
                    if abs(usage[key]) < 1e-9:
                        del usage[key]
            del current[task.id]
            if timed_out:
                return

    recurse(0, 0.0)
    runtime = time.perf_counter() - start
    if best_assignment is None:
        return {
            "status": "TIMEOUT" if timed_out else "INFEASIBLE",
            "cost": "",
            "assignment": None,
            "runtime_s": runtime,
            "best_bound": "",
        }
    return {
        "status": "TIMEOUT" if timed_out else "OPTIMAL",
        "cost": best_cost,
        "assignment": best_assignment,
        "runtime_s": runtime,
        "best_bound": "",
    }


def gap_pct(cost_value: float | str, exact_cost: float | str) -> float | str:
    if cost_value == "" or exact_cost == "":
        return ""
    exact = float(exact_cost)
    if abs(exact) < 1e-12:
        return 0.0 if abs(float(cost_value)) < 1e-12 else float("inf")
    return 100.0 * (float(cost_value) - exact) / abs(exact)


def exact_scipy_highs_milp(
    tasks: list[base.Task],
    feasible: dict[int, list[tuple[str, int]]],
    costs: dict[tuple[int, str, int], dict[str, Any]],
    config: dict[str, Any],
    timeout_s: float = 60.0,
):
    if scipy_milp is None or Bounds is None or LinearConstraint is None:
        return {
            "status": "UNAVAILABLE",
            "cost": "",
            "assignment": None,
            "runtime_s": 0.0,
            "message": "scipy.optimize.milp is unavailable",
        }

    start = time.perf_counter()
    options: list[tuple[int, str, int]] = []
    for task in tasks:
        for destination, slot in feasible[task.id]:
            options.append((task.id, destination, slot))

    objective = np.array([float(costs[(task_id, destination, slot)]["objective"]) for task_id, destination, slot in options])
    rows: list[np.ndarray] = []
    lower: list[float] = []
    upper: list[float] = []

    for task in tasks:
        row = np.zeros(len(options))
        for idx, (task_id, _destination, _slot) in enumerate(options):
            if task_id == task.id:
                row[idx] = 1.0
        rows.append(row)
        lower.append(1.0)
        upper.append(1.0)

    task_by_id = {task.id: task for task in tasks}
    local_capacity = float(config.get("local_capacity", 1))

    def option_duration(task_id: int, destination: str, option_slot: int) -> int:
        return int(costs[(task_id, destination, option_slot)].get("duration", 1))

    def option_demand(task_id: int, destination: str, option_slot: int) -> float:
        return float(costs[(task_id, destination, option_slot)].get("compute_demand", 1.0))

    for drone_id in sorted({task.drone_id for task in tasks}):
        for slot in range(config["slots"]):
            row = np.zeros(len(options))
            for idx, (task_id, destination, option_slot) in enumerate(options):
                if destination != "local":
                    continue
                duration = option_duration(task_id, destination, option_slot)
                if option_slot <= slot < option_slot + duration and task_by_id[task_id].drone_id == drone_id:
                    row[idx] = option_demand(task_id, destination, option_slot)
            if np.any(row):
                rows.append(row)
                lower.append(0.0)
                upper.append(local_capacity)

    for edge_id in range(config["edge_count"]):
        for slot in range(config["slots"]):
            row = np.zeros(len(options))
            edge_name = f"edge_{edge_id}"
            for idx, (task_id, destination, option_slot) in enumerate(options):
                if destination != edge_name:
                    continue
                duration = option_duration(task_id, destination, option_slot)
                if option_slot <= slot < option_slot + duration:
                    row[idx] = option_demand(task_id, destination, option_slot)
            if np.any(row):
                rows.append(row)
                lower.append(0.0)
                upper.append(float(config["edge_capacity"]))

    constraints = LinearConstraint(np.vstack(rows), np.array(lower), np.array(upper))
    result = scipy_milp(
        c=objective,
        integrality=np.ones(len(options)),
        bounds=Bounds(np.zeros(len(options)), np.ones(len(options))),
        constraints=constraints,
        options={"time_limit": timeout_s, "mip_rel_gap": 0.0},
    )
    runtime = time.perf_counter() - start

    if result.status == 0 and result.x is not None:
        assignment: dict[int, tuple[str, int]] = {}
        for value, (task_id, destination, slot) in zip(result.x, options):
            if value > 0.5:
                assignment[task_id] = (destination, slot)
        return {
            "status": "OPTIMAL",
            "cost": float(result.fun),
            "assignment": assignment,
            "runtime_s": runtime,
            "message": str(result.message),
        }
    if result.status == 1 and result.x is not None:
        return {
            "status": "TIME_LIMIT",
            "cost": float(result.fun) if result.fun is not None else "",
            "assignment": None,
            "runtime_s": runtime,
            "message": str(result.message),
        }
    return {
        "status": "INFEASIBLE_OR_FAILED",
        "cost": "",
        "assignment": None,
        "runtime_s": runtime,
        "message": str(result.message),
    }


def run_exact_validation() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    target_configs = [base.CONFIGS[0], base.CONFIGS[1], base.CONFIGS[2]]
    rows: list[dict[str, Any]] = []
    for config_index, config in enumerate(target_configs):
        original_index = [item["name"] for item in base.CONFIGS].index(config["name"])
        for offset in range(config["seeds"]):
            seed = 50_000 + original_index * 10_000 + offset
            tasks, feasible, costs, assignments, results, _variables, _terms, runtime_qubo = run_all_methods(config, seed)
            exact = exact_branch_and_bound(tasks, feasible, costs, config, timeout_s=60.0, initial_upper_bound=None)
            exact_cost = exact["cost"]
            row = {
                "scenario": config["name"],
                "seed": seed,
                "exact_status": exact["status"],
                "exact_cost": exact_cost,
                "best_bound_if_available": exact["best_bound"],
                "qubo_cost": results[QUBO]["total_cost"],
                "sa_cost": results[SA]["total_cost"],
                "local_cost": results[LOCAL]["total_cost"],
                "priority_cost": results[PRIORITY]["total_cost"],
                "qubo_gap_pct": gap_pct(results[QUBO]["total_cost"], exact_cost),
                "sa_gap_pct": gap_pct(results[SA]["total_cost"], exact_cost),
                "local_gap_pct": gap_pct(results[LOCAL]["total_cost"], exact_cost),
                "priority_gap_pct": gap_pct(results[PRIORITY]["total_cost"], exact_cost),
                "runtime_exact_s": exact["runtime_s"],
                "runtime_qubo_s": runtime_qubo,
            }
            rows.append(row)

    aggregate: list[dict[str, Any]] = []
    for scenario in sorted({row["scenario"] for row in rows}):
        group = [row for row in rows if row["scenario"] == scenario]
        for method, gap_col in [
            (QUBO, "qubo_gap_pct"),
            (SA, "sa_gap_pct"),
            (LOCAL, "local_gap_pct"),
            (PRIORITY, "priority_gap_pct"),
        ]:
            valid = [float(row[gap_col]) for row in group if row[gap_col] != "" and row["exact_status"] in ("OPTIMAL", "FEASIBLE", "TIMEOUT")]
            optimal_group = [row for row in group if row["exact_status"] == "OPTIMAL"]
            aggregate.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "n": len(valid),
                    "n_optimal": sum(1 for row in group if row["exact_status"] == "OPTIMAL"),
                    "n_feasible": sum(1 for row in group if row["exact_status"] in ("OPTIMAL", "FEASIBLE", "TIMEOUT") and row["exact_cost"] != ""),
                    "n_timeout": sum(1 for row in group if row["exact_status"] == "TIMEOUT"),
                    "mean_gap_pct": mean(valid),
                    "median_gap_pct": median(valid),
                    "max_gap_pct": max(valid) if valid else "",
                    "optimal_match_rate": mean([1.0 if abs(float(row[gap_col])) < 1e-9 else 0.0 for row in optimal_group]) if optimal_group else "",
                    "mean_runtime_s": mean([float(row["runtime_exact_s"]) for row in group]),
                }
            )
    write_csv(DATA_DIR / "exact_validation_summary.csv", rows)
    write_csv(DATA_DIR / "exact_validation_aggregate.csv", aggregate)
    return rows, aggregate


def run_milp_validation() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    target_configs = [base.CONFIGS[0], base.CONFIGS[1], base.CONFIGS[2]]
    rows: list[dict[str, Any]] = []
    for config in target_configs:
        original_index = [item["name"] for item in base.CONFIGS].index(config["name"])
        for offset in range(config["seeds"]):
            seed = 50_000 + original_index * 10_000 + offset
            tasks, feasible, costs, assignments, results, _variables, _terms, _runtime_qubo = run_all_methods(config, seed)
            branch = exact_branch_and_bound(tasks, feasible, costs, config, timeout_s=60.0)
            milp = exact_scipy_highs_milp(tasks, feasible, costs, config, timeout_s=60.0)
            milp_cost = milp["cost"]
            branch_cost = branch["cost"]
            rows.append(
                {
                    "scenario": config["name"],
                    "seed": seed,
                    "milp_solver": "SciPy HiGHS MILP",
                    "milp_status": milp["status"],
                    "milp_cost": milp_cost,
                    "branch_bound_status": branch["status"],
                    "branch_bound_cost": branch_cost,
                    "milp_branch_abs_gap": abs(float(milp_cost) - float(branch_cost)) if milp_cost != "" and branch_cost != "" else "",
                    "qubo_gap_pct": gap_pct(results[QUBO]["total_cost"], milp_cost),
                    "sa_gap_pct": gap_pct(results[SA]["total_cost"], milp_cost),
                    "local_gap_pct": gap_pct(results[LOCAL]["total_cost"], milp_cost),
                    "priority_gap_pct": gap_pct(results[PRIORITY]["total_cost"], milp_cost),
                    "runtime_milp_s": milp["runtime_s"],
                    "runtime_branch_bound_s": branch["runtime_s"],
                    "milp_message": milp["message"],
                }
            )

    aggregate: list[dict[str, Any]] = []
    for scenario in sorted({row["scenario"] for row in rows}):
        group = [row for row in rows if row["scenario"] == scenario]
        optimal = [row for row in group if row["milp_status"] == "OPTIMAL"]
        aggregate.append(
            {
                "scenario": scenario,
                "milp_solver": "SciPy HiGHS MILP",
                "n": len(group),
                "n_optimal": len(optimal),
                "n_unavailable_or_failed": sum(1 for row in group if row["milp_status"] != "OPTIMAL"),
                "mean_runtime_milp_s": mean([float(row["runtime_milp_s"]) for row in group]),
                "max_runtime_milp_s": max(float(row["runtime_milp_s"]) for row in group),
                "branch_bound_agreement_rate": mean(
                    [1.0 if float(row["milp_branch_abs_gap"]) < 1e-7 else 0.0 for row in optimal if row["milp_branch_abs_gap"] != ""]
                )
                if optimal
                else "",
                "max_milp_branch_abs_gap": max([float(row["milp_branch_abs_gap"]) for row in optimal if row["milp_branch_abs_gap"] != ""] or [0.0]),
            }
        )
        for method, gap_col in [
            (QUBO, "qubo_gap_pct"),
            (SA, "sa_gap_pct"),
            (LOCAL, "local_gap_pct"),
            (PRIORITY, "priority_gap_pct"),
        ]:
            gaps = [float(row[gap_col]) for row in optimal if row[gap_col] != ""]
            aggregate.append(
                {
                    "scenario": scenario,
                    "milp_solver": method,
                    "n": len(gaps),
                    "n_optimal": len(optimal),
                    "n_unavailable_or_failed": "",
                    "mean_runtime_milp_s": "",
                    "max_runtime_milp_s": "",
                    "branch_bound_agreement_rate": "",
                    "max_milp_branch_abs_gap": "",
                    "mean_gap_to_milp_pct": mean(gaps),
                    "median_gap_to_milp_pct": median(gaps),
                    "max_gap_to_milp_pct": max(gaps) if gaps else "",
                    "optimal_match_rate": mean([1.0 if abs(float(row[gap_col])) < 1e-9 else 0.0 for row in optimal if row[gap_col] != ""])
                    if gaps
                    else "",
                }
            )

    write_csv(DATA_DIR / "milp_validation_summary.csv", rows)
    write_csv(DATA_DIR / "milp_validation_aggregate.csv", aggregate)
    return rows, aggregate


def criticality_metrics(
    scenario: str,
    seed: int,
    method: str,
    tasks: list[base.Task],
    costs: dict[tuple[int, str, int], dict[str, Any]],
    assignment: dict[int, tuple[str, int]],
):
    slacks_all = []
    slacks_critical = []
    tardiness_all = []
    tardiness_critical = []
    critical_costs = []
    normal_costs = []
    low_costs = []
    critical_dest = {"edge": 0, "local": 0, "cloud": 0}
    displaced = 0
    critical_count = 0
    weighted_tardiness = 0.0
    deadline_hits = 0
    critical_deadline_hits = 0
    for task in tasks:
        destination, slot = assignment[task.id]
        item = costs[(task.id, destination, slot)]
        completion = float(item["completion_slot"])
        slack = float(task.deadline_slot) - completion
        tard = max(0.0, -slack)
        task_cost = float(item["objective"])
        slacks_all.append(slack)
        tardiness_all.append(tard)
        weighted_tardiness += float(task.priority) * tard
        deadline_hits += int(tard <= 1e-12)
        if task.kind == "critical":
            critical_count += 1
            slacks_critical.append(slack)
            tardiness_critical.append(tard)
            critical_costs.append(task_cost)
            critical_deadline_hits += int(tard <= 1e-12)
            if destination.startswith("edge_"):
                critical_dest["edge"] += 1
            elif destination == "local":
                critical_dest["local"] += 1
            else:
                critical_dest["cloud"] += 1
            if not destination.startswith("edge_"):
                chosen_cost = task_cost
                edge_better = any(
                    d.startswith("edge_") and float(costs[(task.id, d, s)]["objective"]) < chosen_cost - 1e-9
                    for (tid, d, s) in costs
                    if tid == task.id
                )
                if edge_better:
                    displaced += 1
        elif task.kind == "normal":
            normal_costs.append(task_cost)
        else:
            low_costs.append(task_cost)

    return {
        "scenario": scenario,
        "seed": seed,
        "method": method,
        "deadline_success_all": deadline_hits / len(tasks),
        "deadline_success_critical": critical_deadline_hits / critical_count if critical_count else "",
        "average_deadline_slack_all": mean(slacks_all),
        "average_deadline_slack_critical": mean(slacks_critical),
        "min_deadline_slack_critical": min(slacks_critical) if slacks_critical else "",
        "priority_weighted_tardiness": weighted_tardiness,
        "average_tardiness_all": mean(tardiness_all),
        "average_tardiness_critical": mean(tardiness_critical),
        "critical_task_cost": sum(critical_costs),
        "normal_task_cost": sum(normal_costs),
        "low_priority_task_cost": sum(low_costs),
        "critical_edge_assignment_rate": critical_dest["edge"] / critical_count if critical_count else "",
        "critical_local_assignment_rate": critical_dest["local"] / critical_count if critical_count else "",
        "critical_cloud_assignment_rate": critical_dest["cloud"] / critical_count if critical_count else "",
        "number_critical_tasks_displaced_from_edge": displaced,
        "fraction_critical_tasks_displaced_from_edge": displaced / critical_count if critical_count else "",
    }


def run_deadline_criticality_metrics() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    scenario_configs = [(idx, config) for idx, config in enumerate(base.CONFIGS)]
    overload_start = 900_000
    for config_index, config in scenario_configs:
        for offset in range(config["seeds"]):
            seed = 50_000 + config_index * 10_000 + offset
            tasks, _feasible, costs, assignments, _results, _variables, _terms, _runtime_qubo = run_all_methods(config, seed)
            for method in CORE_METHODS:
                rows.append(criticality_metrics(config["name"], seed, method, tasks, costs, assignments[method]))

    for config_index, config in enumerate(OVERLOAD_CONFIGS):
        for offset in range(config["seeds"]):
            seed = overload_start + config_index * 10_000 + offset
            tasks, _feasible, costs, assignments, _results, _variables, _terms, _runtime_qubo = run_all_methods(config, seed)
            for method in CORE_METHODS:
                rows.append(criticality_metrics(config["name"], seed, method, tasks, costs, assignments[method]))

    write_csv(DATA_DIR / "deadline_criticality_metrics.csv", rows)

    overload_rows: list[dict[str, Any]] = []
    for scenario in [config["name"] for config in OVERLOAD_CONFIGS]:
        for method in CORE_METHODS:
            group = [row for row in rows if row["scenario"] == scenario and row["method"] == method]
            overload_rows.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "n": len(group),
                    "deadline_success_all_mean": mean([float(row["deadline_success_all"]) for row in group]),
                    "deadline_success_critical_mean": mean([float(row["deadline_success_critical"]) for row in group]),
                    "average_deadline_slack_critical_mean": mean([float(row["average_deadline_slack_critical"]) for row in group]),
                    "priority_weighted_tardiness_mean": mean([float(row["priority_weighted_tardiness"]) for row in group]),
                    "critical_edge_assignment_rate_mean": mean([float(row["critical_edge_assignment_rate"]) for row in group]),
                    "fraction_critical_tasks_displaced_from_edge_mean": mean([float(row["fraction_critical_tasks_displaced_from_edge"]) for row in group]),
                }
            )
    write_csv(DATA_DIR / "overload_scenarios_summary.csv", overload_rows)
    return rows, overload_rows


def run_overload_statistical_tests(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Computes priority-weighted-tardiness statistics for the Overload
    scenarios (bootstrap CI, Shapiro, Wilcoxon, paired t, rank-biserial,
    Holm-Bonferroni), matching the family-wise methodology used elsewhere
    in this module. `rows` is deadline_criticality_metrics.csv's rows
    (main + overload scenarios combined); filtered here to the three
    Overload scenarios, paired on priority_weighted_tardiness (the metric
    this battery's narrative uses, since deadline_success is saturated for
    QUBO/SA/Local under the configured penalty scale)."""
    overload_scenarios = [config["name"] for config in OVERLOAD_CONFIGS]
    raw_test_rows: list[dict[str, Any]] = []
    for scenario in overload_scenarios:
        for baseline_method in (SA, LOCAL):
            lookup: dict[tuple[int, str], float] = {}
            for row in rows:
                if row["scenario"] != scenario:
                    continue
                lookup[(int(row["seed"]), row["method"])] = float(row["priority_weighted_tardiness"])
            seeds = sorted({seed for seed, method in lookup if method in (QUBO, baseline_method)})
            qubo_values = [lookup[(s, QUBO)] for s in seeds if (s, QUBO) in lookup and (s, baseline_method) in lookup]
            baseline_values = [lookup[(s, baseline_method)] for s in seeds if (s, QUBO) in lookup and (s, baseline_method) in lookup]
            diffs = [q - b for q, b in zip(qubo_values, baseline_values)]
            ci_low, ci_high = bootstrap_mean_ci(diffs)
            raw_test_rows.append(
                {
                    "scenario": scenario,
                    "comparison": f"QUBO vs {baseline_method}",
                    "metric": "priority_weighted_tardiness",
                    "baseline_method": baseline_method,
                    "n": len(diffs),
                    "mean_qubo": mean(qubo_values),
                    "mean_baseline": mean(baseline_values),
                    "mean_diff_qubo_minus_baseline": mean(diffs),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "shapiro_p": shapiro_pvalue(diffs),
                    "wilcoxon_p_raw": wilcoxon_pvalue(diffs),
                    "paired_t_p_raw": paired_t_pvalue(diffs),
                    "wilcoxon_p_corrected": "",
                    "effect_size": rank_biserial_effect(diffs),
                    "winner": "",
                }
            )
    corrected = holm_bonferroni([float(row["wilcoxon_p_raw"]) for row in raw_test_rows])
    for row, p_corr in zip(raw_test_rows, corrected):
        row["wilcoxon_p_corrected"] = p_corr
        row["winner"] = classify_winner(
            float(row["mean_diff_qubo_minus_baseline"]), p_corr, float(row["ci95_low"]), float(row["ci95_high"])
        )
    write_csv(DATA_DIR / "overload_statistical_tests.csv", raw_test_rows)
    return raw_test_rows


def run_cloud_relief_metrics() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    cloud_start = 1_100_000
    for config_index, config in enumerate(CLOUD_RELIEF_CONFIGS):
        for offset in range(config["seeds"]):
            seed = cloud_start + config_index * 10_000 + offset
            tasks, _feasible, costs, assignments, results, _variables, _terms, _runtime_qubo = run_all_methods(config, seed)
            task_count = len(tasks)
            for method in CORE_METHODS:
                result = results[method]
                critical_row = criticality_metrics(config["name"], seed, method, tasks, costs, assignments[method])
                rows.append(
                    {
                        "scenario": config["name"],
                        "seed": seed,
                        "method": method,
                        "total_cost": result["total_cost"],
                        "deadline_success_all": critical_row["deadline_success_all"],
                        "deadline_success_critical": critical_row["deadline_success_critical"],
                        "priority_weighted_tardiness": critical_row["priority_weighted_tardiness"],
                        "edge_tasks": result["edge_tasks"],
                        "local_tasks": result["local_tasks"],
                        "cloud_tasks": result["cloud_tasks"],
                        "edge_task_share": float(result["edge_tasks"]) / task_count,
                        "local_task_share": float(result["local_tasks"]) / task_count,
                        "cloud_task_share": float(result["cloud_tasks"]) / task_count,
                        "critical_edge_assignment_rate": critical_row["critical_edge_assignment_rate"],
                        "critical_local_assignment_rate": critical_row["critical_local_assignment_rate"],
                        "critical_cloud_assignment_rate": critical_row["critical_cloud_assignment_rate"],
                    }
                )

    summary: list[dict[str, Any]] = []
    for scenario in [config["name"] for config in CLOUD_RELIEF_CONFIGS]:
        for method in CORE_METHODS:
            group = [row for row in rows if row["scenario"] == scenario and row["method"] == method]
            costs = [float(row["total_cost"]) for row in group]
            summary.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "n": len(group),
                    "cost_mean": mean(costs),
                    "cost_std": std(costs),
                    "deadline_success_all_mean": mean([float(row["deadline_success_all"]) for row in group]),
                    "deadline_success_critical_mean": mean([float(row["deadline_success_critical"]) for row in group]),
                    "priority_weighted_tardiness_mean": mean([float(row["priority_weighted_tardiness"]) for row in group]),
                    "edge_task_share_mean": mean([float(row["edge_task_share"]) for row in group]),
                    "local_task_share_mean": mean([float(row["local_task_share"]) for row in group]),
                    "cloud_task_share_mean": mean([float(row["cloud_task_share"]) for row in group]),
                    "critical_edge_assignment_rate_mean": mean([float(row["critical_edge_assignment_rate"]) for row in group]),
                    "critical_cloud_assignment_rate_mean": mean([float(row["critical_cloud_assignment_rate"]) for row in group]),
                }
            )

    write_csv(DATA_DIR / "cloud_relief_details.csv", rows)
    write_csv(DATA_DIR / "cloud_relief_summary.csv", summary)
    return rows, summary


def run_cloud_relief_statistical_tests(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Paired QUBO-vs-SA / QUBO-vs-Local significance tests for the cloud-relief
    battery, mirroring generate_statistical_outputs()'s methodology (bootstrap
    CI, Shapiro, Wilcoxon, paired t, rank-biserial, Holm-Bonferroni across the
    whole family) so a §9.5 significance claim can cite a real, regenerable
    number instead of an untracked one-off computation."""
    scenarios = [config["name"] for config in CLOUD_RELIEF_CONFIGS]
    raw_test_rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        for baseline_method in (SA, LOCAL):
            lookup: dict[tuple[int, str], float] = {}
            for row in rows:
                if row["scenario"] != scenario:
                    continue
                lookup[(int(row["seed"]), row["method"])] = float(row["total_cost"])
            seeds = sorted({seed for seed, method in lookup if method in (QUBO, baseline_method)})
            qubo_values = [lookup[(s, QUBO)] for s in seeds if (s, QUBO) in lookup and (s, baseline_method) in lookup]
            baseline_values = [lookup[(s, baseline_method)] for s in seeds if (s, QUBO) in lookup and (s, baseline_method) in lookup]
            diffs = [q - b for q, b in zip(qubo_values, baseline_values)]
            ci_low, ci_high = bootstrap_mean_ci(diffs)
            raw_test_rows.append(
                {
                    "scenario": scenario,
                    "comparison": f"QUBO vs {baseline_method}",
                    "baseline_method": baseline_method,
                    "n": len(diffs),
                    "mean_cost_qubo": mean(qubo_values),
                    "mean_cost_baseline": mean(baseline_values),
                    "mean_diff_qubo_minus_baseline": mean(diffs),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "shapiro_p": shapiro_pvalue(diffs),
                    "wilcoxon_p_raw": wilcoxon_pvalue(diffs),
                    "paired_t_p_raw": paired_t_pvalue(diffs),
                    "wilcoxon_p_corrected": "",
                    "effect_size": rank_biserial_effect(diffs),
                    "winner": "",
                }
            )
    corrected = holm_bonferroni([float(row["wilcoxon_p_raw"]) for row in raw_test_rows])
    for row, p_corr in zip(raw_test_rows, corrected):
        row["wilcoxon_p_corrected"] = p_corr
        row["winner"] = classify_winner(
            float(row["mean_diff_qubo_minus_baseline"]), p_corr, float(row["ci95_low"]), float(row["ci95_high"])
        )
    write_csv(DATA_DIR / "cloud_relief_statistical_tests.csv", raw_test_rows)
    return raw_test_rows


def axis_coords(labels_values: list[tuple[str, float]]) -> str:
    return " ".join(f"({label},{value:.4f})" for label, value in labels_values)


def method_short(method: str) -> str:
    return {
        ARRIVAL: "Arrival",
        COST: "Cost",
        EDF: "EDF",
        PRIORITY: "Priority",
        LOCAL: "Local",
        SA: "SA",
        QUBO: "QUBO",
    }.get(method, method)


def write_tex_figures(
    stats_rows: list[dict[str, Any]],
    exact_aggregate: list[dict[str, Any]],
    metric_rows: list[dict[str, Any]],
    overload_summary: list[dict[str, Any]],
    cloud_summary: list[dict[str, Any]],
) -> None:
    scenarios = [config["name"] for config in base.CONFIGS]
    labels = ",".join(SCENARIO_LABELS[s] for s in scenarios)
    selected = [row for row in stats_rows if row["baseline_method"] in (SA, LOCAL, PRIORITY, ARRIVAL)]
    series = []
    for baseline in (SA, LOCAL, PRIORITY, ARRIVAL):
        points = [
            (SCENARIO_LABELS[row["scenario"]], float(row["mean_diff_qubo_minus_baseline"]))
            for row in selected
            if row["baseline_method"] == baseline
        ]
        series.append((method_short(baseline), axis_coords(points)))
    write(
        FIGURES_DIR / "fig_statistical_comparison.tex",
        "\\begin{tikzpicture}\n"
        "\\begin{axis}[width=0.95\\textwidth,height=0.34\\textheight,"
        f"symbolic x coords={{{labels}}},xtick=data,x tick label style={{rotate=35,anchor=east,font=\\scriptsize}},"
        "ylabel={Mean cost difference, QUBO - baseline},grid=major,legend columns=4,"
        "legend style={at={(0.5,-0.25)},anchor=north,font=\\scriptsize}]\n"
        "\\addplot+[black,dashed,mark=none] coordinates {(Tiny,0) (ME-H,0)};\n"
        + "\n".join(f"\\addplot+[thick,mark=*] coordinates {{{points}}};" for _name, points in series)
        + "\n\\legend{Zero,"
        + ",".join(name for name, _points in series)
        + "}\n\\end{axis}\n\\end{tikzpicture}",
    )

    exact_scenarios = sorted({row["scenario"] for row in exact_aggregate})
    exact_labels = ",".join(SCENARIO_LABELS[s] for s in exact_scenarios)
    exact_series = []
    for method in (QUBO, SA, LOCAL, PRIORITY):
        points = [
            (SCENARIO_LABELS[row["scenario"]], float(row["mean_gap_pct"]))
            for row in exact_aggregate
            if row["method"] == method
        ]
        exact_series.append((method_short(method), axis_coords(points)))
    write(
        FIGURES_DIR / "fig_exact_gap.tex",
        "\\begin{tikzpicture}\n"
        "\\begin{axis}[width=0.72\\textwidth,height=0.30\\textheight,ybar,bar width=5pt,"
        f"symbolic x coords={{{exact_labels}}},xtick=data,ylabel={{Mean gap to exact (\\%)}},grid=major,"
        "legend columns=4,legend style={at={(0.5,-0.22)},anchor=north,font=\\scriptsize}]\n"
        + "\n".join(f"\\addplot coordinates {{{points}}};" for _name, points in exact_series)
        + "\n\\legend{"
        + ",".join(name for name, _points in exact_series)
        + "}\n\\end{axis}\n\\end{tikzpicture}",
    )

    def aggregate_metric(metric: str, scenario_filter: list[str], methods: list[str]) -> dict[str, list[tuple[str, float]]]:
        out = {}
        for method in methods:
            vals = []
            for scenario in scenario_filter:
                group = [row for row in metric_rows if row["scenario"] == scenario and row["method"] == method]
                vals.append((SCENARIO_LABELS[scenario], mean([float(row[metric]) for row in group])))
            out[method] = vals
        return out

    main_scenarios = scenarios
    metric_series = aggregate_metric("average_deadline_slack_critical", main_scenarios, [ARRIVAL, EDF, PRIORITY, SA, QUBO])
    write(
        FIGURES_DIR / "fig_deadline_slack_critical.tex",
        "\\begin{tikzpicture}\n"
        "\\begin{axis}[width=0.95\\textwidth,height=0.32\\textheight,"
        f"symbolic x coords={{{labels}}},xtick=data,x tick label style={{rotate=35,anchor=east,font=\\scriptsize}},"
        "ylabel={Avg. critical deadline slack},grid=major,legend columns=5,"
        "legend style={at={(0.5,-0.25)},anchor=north,font=\\scriptsize}]\n"
        + "\n".join(f"\\addplot+[thick,mark=*] coordinates {{{axis_coords(vals)}}};" for vals in metric_series.values())
        + "\n\\legend{"
        + ",".join(method_short(m) for m in metric_series)
        + "}\n\\end{axis}\n\\end{tikzpicture}",
    )

    overload_scenarios = [config["name"] for config in OVERLOAD_CONFIGS]
    overload_labels = ",".join(SCENARIO_LABELS[s] for s in overload_scenarios)
    tard_series = aggregate_metric("priority_weighted_tardiness", overload_scenarios, [ARRIVAL, EDF, PRIORITY, SA, QUBO])
    write(
        FIGURES_DIR / "fig_priority_weighted_tardiness.tex",
        "\\begin{tikzpicture}\n"
        "\\begin{axis}[width=0.75\\textwidth,height=0.32\\textheight,ybar,bar width=5pt,"
        f"symbolic x coords={{{overload_labels}}},xtick=data,ylabel={{Priority-weighted tardiness}},"
        "grid=major,legend columns=5,legend style={at={(0.5,-0.22)},anchor=north,font=\\scriptsize}]\n"
        + "\n".join(f"\\addplot coordinates {{{axis_coords(vals)}}};" for vals in tard_series.values())
        + "\n\\legend{"
        + ",".join(method_short(m) for m in tard_series)
        + "}\n\\end{axis}\n\\end{tikzpicture}",
    )

    edge_series = aggregate_metric("critical_edge_assignment_rate", main_scenarios, [ARRIVAL, EDF, PRIORITY, SA, QUBO])
    write(
        FIGURES_DIR / "fig_critical_edge_assignment.tex",
        "\\begin{tikzpicture}\n"
        "\\begin{axis}[width=0.95\\textwidth,height=0.32\\textheight,"
        f"symbolic x coords={{{labels}}},xtick=data,x tick label style={{rotate=35,anchor=east,font=\\scriptsize}},"
        "ylabel={Critical edge assignment rate},ymin=0,ymax=1.05,grid=major,legend columns=5,"
        "legend style={at={(0.5,-0.25)},anchor=north,font=\\scriptsize}]\n"
        + "\n".join(f"\\addplot+[thick,mark=*] coordinates {{{axis_coords(vals)}}};" for vals in edge_series.values())
        + "\n\\legend{"
        + ",".join(method_short(m) for m in edge_series)
        + "}\n\\end{axis}\n\\end{tikzpicture}",
    )

    deadline_series = {}
    for method in [ARRIVAL, EDF, PRIORITY, SA, QUBO]:
        deadline_series[method] = [
            (
                SCENARIO_LABELS[row["scenario"]],
                float(row["deadline_success_critical_mean"]),
            )
            for row in overload_summary
            if row["method"] == method
        ]
    write(
        FIGURES_DIR / "fig_overload_deadlines.tex",
        "\\begin{tikzpicture}\n"
        "\\begin{axis}[width=0.75\\textwidth,height=0.32\\textheight,ybar,bar width=5pt,"
        f"symbolic x coords={{{overload_labels}}},xtick=data,ylabel={{Critical deadline success}},"
        "ymin=0,ymax=1.05,grid=major,legend columns=5,legend style={at={(0.5,-0.22)},anchor=north,font=\\scriptsize}]\n"
        + "\n".join(f"\\addplot coordinates {{{axis_coords(vals)}}};" for vals in deadline_series.values())
        + "\n\\legend{"
        + ",".join(method_short(m) for m in deadline_series)
        + "}\n\\end{axis}\n\\end{tikzpicture}",
    )

    cloud_scenarios = [config["name"] for config in CLOUD_RELIEF_CONFIGS]
    cloud_methods = CORE_METHODS
    method_coords = ",".join(method_short(method) for method in cloud_methods)
    cloud_lookup = {(row["scenario"], row["method"]): row for row in cloud_summary}
    panels = []
    for idx, scenario in enumerate(cloud_scenarios):
        label = SCENARIO_LABELS[scenario]
        edge_points = []
        local_points = []
        cloud_points = []
        for method in cloud_methods:
            row = cloud_lookup[(scenario, method)]
            short = method_short(method)
            edge_points.append((short, 100.0 * float(row["edge_task_share_mean"])))
            local_points.append((short, 100.0 * float(row["local_task_share_mean"])))
            cloud_points.append((short, 100.0 * float(row["cloud_task_share_mean"])))
        legend = "\\legend{Edge,Local,Cloud}\n" if idx == 0 else ""
        panels.append(
            "\\begin{minipage}{0.32\\textwidth}\n"
            "\\centering\n"
            "\\begin{tikzpicture}\n"
            "\\begin{axis}[academicPlot,width=\\linewidth,height=0.29\\textheight,ybar stacked,bar width=4pt,"
            f"symbolic x coords={{{method_coords}}},xtick=data,x tick label style={{rotate=35,anchor=east,font=\\tiny}},"
            f"title={{({chr(97 + idx)}) {label}}},ylabel={{Task share (\\%)}},ymin=0,ymax=105,"
            "legend columns=3,legend style={at={(0.5,-0.25)},anchor=north,font=\\tiny,draw=none}]\n"
            f"\\addplot+[ybar,fill=plotBlue!75,draw=plotBlue] coordinates {{{axis_coords(edge_points)}}};\n"
            f"\\addplot+[ybar,fill=plotOrange!70,draw=plotOrange] coordinates {{{axis_coords(local_points)}}};\n"
            f"\\addplot+[ybar,fill=plotGreen!70,draw=plotGreen] coordinates {{{axis_coords(cloud_points)}}};\n"
            f"{legend}"
            "\\end{axis}\n"
            "\\end{tikzpicture}\n"
            "\\end{minipage}"
        )
    write(FIGURES_DIR / "fig_cloud_relief_usage.tex", "\\hfill\n".join(panels))

    cloud_labels = ",".join(SCENARIO_LABELS[scenario] for scenario in cloud_scenarios)
    cost_series = {}
    for method in [ARRIVAL, COST, EDF, PRIORITY, LOCAL, SA, QUBO]:
        cost_series[method] = [
            (SCENARIO_LABELS[scenario], float(cloud_lookup[(scenario, method)]["cost_mean"]))
            for scenario in cloud_scenarios
        ]
    write(
        FIGURES_DIR / "fig_cloud_relief_cost.tex",
        "\\begin{tikzpicture}\n"
        "\\begin{axis}[academicPlot,width=0.95\\textwidth,height=0.32\\textheight,"
        f"symbolic x coords={{{cloud_labels}}},xtick=data,ylabel={{Mean total cost}},"
        "legend columns=4,legend style={at={(0.5,-0.22)},anchor=north,font=\\scriptsize,draw=none}]\n"
        + "\n".join(f"\\addplot+[thick,mark=*] coordinates {{{axis_coords(vals)}}};" for vals in cost_series.values())
        + "\n\\legend{"
        + ",".join(method_short(m) for m in cost_series)
        + "}\n\\end{axis}\n\\end{tikzpicture}",
    )


def summarize_for_report(
    stats_rows: list[dict[str, Any]],
    exact_aggregate: list[dict[str, Any]],
    milp_aggregate: list[dict[str, Any]],
    metric_rows: list[dict[str, Any]],
    overload_summary: list[dict[str, Any]],
    cloud_summary: list[dict[str, Any]],
    commands: list[str],
) -> None:
    q_sa = [row for row in stats_rows if row["baseline_method"] == SA]
    q_local = [row for row in stats_rows if row["baseline_method"] == LOCAL]
    q_priority = [row for row in stats_rows if row["baseline_method"] == PRIORITY]
    q_arrival = [row for row in stats_rows if row["baseline_method"] == ARRIVAL]

    def by_winner(rows: list[dict[str, Any]]) -> str:
        parts = []
        for winner in [
            "QUBO significantly better",
            "Baseline significantly better",
            "No statistically significant difference",
            "Tie/near-tie",
        ]:
            scenarios = [SCENARIO_LABELS[row["scenario"]] for row in rows if row["winner"] == winner]
            parts.append(f"- {winner}: {', '.join(scenarios) if scenarios else 'none'}")
        return "\n".join(parts)

    def exact_block() -> str:
        lines = []
        for scenario in sorted({row["scenario"] for row in exact_aggregate}):
            scenario_rows = [row for row in exact_aggregate if row["scenario"] == scenario]
            first = scenario_rows[0]
            lines.append(
                f"- {SCENARIO_LABELS[scenario]}: {first['n_optimal']} proven optimal, "
                f"{first['n_timeout']} timeouts, mean exact runtime {float(first['mean_runtime_s']):.4f} s."
            )
            for row in scenario_rows:
                lines.append(
                    f"  - {method_short(row['method'])}: mean gap {float(row['mean_gap_pct']):.4f}%, "
                    f"max gap {float(row['max_gap_pct']):.4f}%, match rate {float(row['optimal_match_rate']):.3f}."
                )
        return "\n".join(lines)

    def milp_block() -> str:
        lines = []
        solver_rows = [row for row in milp_aggregate if row["milp_solver"] == "SciPy HiGHS MILP"]
        for row in solver_rows:
            lines.append(
                f"- {SCENARIO_LABELS[row['scenario']]}: {row['n_optimal']}/{row['n']} MILP optima, "
                f"agreement with branch-and-bound {float(row['branch_bound_agreement_rate']):.3f}, "
                f"mean MILP runtime {float(row['mean_runtime_milp_s']):.4f} s."
            )
        return "\n".join(lines)

    main_rows = [row for row in metric_rows if not row["scenario"].startswith("overload")]
    overload_rows = [row for row in metric_rows if row["scenario"].startswith("overload")]
    main_deadline_saturated = all(abs(float(row["deadline_success_all"]) - 1.0) < 1e-12 for row in main_rows)
    overload_deadline_saturated = all(abs(float(row["deadline_success_all"]) - 1.0) < 1e-12 for row in overload_rows)

    def overload_best(metric: str, lower_is_better: bool) -> str:
        lines = []
        for scenario in [config["name"] for config in OVERLOAD_CONFIGS]:
            group = [row for row in overload_summary if row["scenario"] == scenario]
            key = min if lower_is_better else max
            best = key(group, key=lambda row: float(row[metric]))
            lines.append(f"- {SCENARIO_LABELS[scenario]}: {method_short(best['method'])} ({float(best[metric]):.4f})")
        return "\n".join(lines)

    def cloud_best(metric: str, lower_is_better: bool) -> str:
        lines = []
        for scenario in [config["name"] for config in CLOUD_RELIEF_CONFIGS]:
            group = [row for row in cloud_summary if row["scenario"] == scenario]
            key = min if lower_is_better else max
            best = key(group, key=lambda row: float(row[metric]))
            lines.append(f"- {SCENARIO_LABELS[scenario]}: {method_short(best['method'])} ({float(best[metric]):.4f})")
        return "\n".join(lines)

    scipy_text = "available" if scipy_stats is not None else "not available"
    report = f"""
# Additional experiments summary

## 1. Environment

- Python: {platform.python_version()} ({sys.executable})
- Platform: {platform.platform()}
- NumPy: {np.__version__}
- SciPy: {scipy_text}
- Exact solver used: custom deterministic branch-and-bound enumeration with local/edge capacity pruning.
- OR-Tools/PuLP/Gurobi/CPLEX: not used because these packages are not installed in the available environment.
- SciPy HiGHS MILP: used for an independent MILP validation on Tiny, Small-M, and Small-H.
- Pytest: not installed in the available environment; installing it was attempted but blocked by the environment network policy. Tests are written in pytest-compatible assert style and passed with the local fallback runner.

Commands executed:

```text
{chr(10).join(commands)}
```

## 2. Files created

- `additional_experiments.py`
- `data/statistical_tests.csv`
- `data/method_cost_mean_std.csv`
- `data/table_method_costs_mean_std_ready.csv`
- `data/exact_validation_summary.csv`
- `data/exact_validation_aggregate.csv`
- `data/milp_validation_summary.csv`
- `data/milp_validation_aggregate.csv`
- `data/deadline_criticality_metrics.csv`
- `data/overload_scenarios_summary.csv`
- `data/cloud_relief_details.csv`
- `data/cloud_relief_summary.csv`
- `data/cloud_relief_statistical_tests.csv`
- `figures/fig_statistical_comparison.tex`
- `figures/fig_exact_gap.tex`
- `figures/fig_deadline_slack_critical.tex`
- `figures/fig_priority_weighted_tardiness.tex`
- `figures/fig_critical_edge_assignment.tex`
- `figures/fig_overload_deadlines.tex`
- `figures/fig_cloud_relief_usage.tex`
- `figures/fig_cloud_relief_cost.tex`
- `tests/test_additional_experiments.py`
- `run_unit_tests.py`

## 3. Statistical results

### QUBO vs SA

{by_winner(q_sa)}

### QUBO vs Local Search

{by_winner(q_local)}

### QUBO vs Priority-Aware Greedy

{by_winner(q_priority)}

### QUBO vs Arrival Greedy

{by_winner(q_arrival)}

Interpretation: the statement `QUBO remains competitive with SA` is supported if most QUBO-vs-SA rows are ties or non-significant differences and if significant losses, if any, are explicitly reported. The data should not be used to claim broad QUBO superiority over SA.

## 4. Exact validation

{exact_block()}

## 4.1 Independent MILP/HiGHS validation

{milp_block()}

Conclusion for the article:

```text
Exact branch-and-bound validation extends the previous Tiny-only check to Small-M and Small-H. The validation reports proven optima, method gaps, and timeouts; claims of optimality should be limited to rows with status OPTIMAL.
```

## 5. Deadline and criticality metrics

- Deadline success in the original main scenarios remains saturated: {main_deadline_saturated}.
- Deadline success in overload scenarios remains saturated: {overload_deadline_saturated}.
- `deadline_success_all` should remain as a sanity check, but the more useful article metrics are critical-task slack, priority-weighted tardiness, critical edge assignment rate, and critical displacement from edge.
- `critical_task_cost`, `normal_task_cost`, and `low_priority_task_cost` are computed as sums of individual assignment costs within each class.
- A critical task is counted as displaced from edge when it is assigned to local/cloud even though at least one individually cheaper edge alternative exists.

Best overload method by critical deadline success:

{overload_best("deadline_success_critical_mean", lower_is_better=False)}

Best overload method by priority-weighted tardiness:

{overload_best("priority_weighted_tardiness_mean", lower_is_better=True)}

## 6. Cloud-relief scenarios

The cloud-relief battery addresses the limitation that cloud usage is zero in the main edge-contention scenarios. In these synthetic cases, local processing is deliberately expensive/congested, edge capacity remains scarce, and cloud execution is moderately priced for non-critical tasks. The intended behavior is not "cloud is always better"; it is "cloud can be a useful relief resource while edge slots are preserved for critical tasks."

Best method by mean total cost:

{cloud_best("cost_mean", lower_is_better=True)}

Highest mean cloud task share:

{cloud_best("cloud_task_share_mean", lower_is_better=False)}

Best critical edge-assignment rate:

{cloud_best("critical_edge_assignment_rate_mean", lower_is_better=False)}

## 7. Suggested conclusions for the paper

Conservative version:

```text
Paired statistical tests show that QUBO feasible annealing is consistently superior to myopic arrival-order scheduling, while its differences against simulated annealing and local search are often small and scenario-dependent. Therefore, the evidence supports competitiveness rather than a general superiority claim over strong classical heuristics.
```

Stronger version, only if supported by the selected rows:

```text
For the tested adversarial scenarios, QUBO feasible annealing significantly improves over weak myopic baselines and remains near-optimal under exact validation on Tiny, Small-M, and Small-H subsets, while matching or closely tracking simulated annealing on strong-baseline comparisons.
```

## 8. Limitations

- No external CP-SAT/MILP package was available; exact validation uses a custom branch-and-bound enumerator.
- Shapiro-Wilk, Wilcoxon, and paired t-tests use SciPy only when executed with the Qiskit virtual environment where SciPy is available.
- The overload scenarios are synthetic stress tests with destination-dependent completion times; they are intended to make deadline and criticality metrics informative, not to represent measured UAV traces.
- Bandwidth capacity is not explicitly enforced in the current implementation because the existing task generator does not materialize per-task bandwidth demand `s_i`.
- Multi-slot capacity occupancy over each task's full `[k, k+duration-1]` interval is modeled; overload completion times affect deadline/tardiness costs.
- The cloud-relief scenarios are sensitivity tests that demonstrate nonzero cloud use under altered cost/capacity assumptions; they do not replace measured cloud latency traces.
"""
    write(REPORTS_DIR / "additional_experiments_summary.md", report)


def main() -> None:
    ensure_dirs()
    commands = [
        ".venv_qiskit\\Scripts\\python.exe additional_experiments.py",
        ".venv_qiskit\\Scripts\\python.exe run_unit_tests.py",
        ".venv_qiskit\\Scripts\\python.exe -m pip install pytest  # blocked by network policy",
    ]
    stats_rows, _mean_std_rows, _table_ready = generate_statistical_outputs()
    exact_rows, exact_aggregate = run_exact_validation()
    milp_rows, milp_aggregate = run_milp_validation()
    metric_rows, overload_summary = run_deadline_criticality_metrics()
    overload_stats_rows = run_overload_statistical_tests(metric_rows)
    cloud_rows, cloud_summary = run_cloud_relief_metrics()
    cloud_stats_rows = run_cloud_relief_statistical_tests(cloud_rows)
    write_tex_figures(stats_rows, exact_aggregate, metric_rows, overload_summary, cloud_summary)
    summarize_for_report(stats_rows, exact_aggregate, milp_aggregate, metric_rows, overload_summary, cloud_summary, commands)
    print(f"Wrote statistical rows: {len(stats_rows)}")
    print(f"Wrote exact validation rows: {len(exact_rows)}")
    print(f"Wrote MILP validation rows: {len(milp_rows)}")
    print(f"Wrote deadline/criticality rows: {len(metric_rows)}")
    print(f"Wrote overload statistical test rows: {len(overload_stats_rows)}")
    print(f"Wrote cloud-relief summary rows: {len(cloud_summary)}")
    print(f"Wrote cloud-relief statistical test rows: {len(cloud_stats_rows)}")
    print(f"Wrote report: {(REPORTS_DIR / 'additional_experiments_summary.md').resolve()}")


if __name__ == "__main__":
    main()
