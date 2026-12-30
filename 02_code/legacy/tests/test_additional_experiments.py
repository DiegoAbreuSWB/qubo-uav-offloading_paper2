from __future__ import annotations

import math

import additional_experiments as ae
import run_article_extended_experiments as base


def test_holm_bonferroni_monotonic_and_bounded():
    adjusted = ae.holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert len(adjusted) == 4
    assert all(0.0 <= value <= 1.0 for value in adjusted)
    ordered = sorted(zip([0.01, 0.04, 0.03, 0.20], adjusted))
    assert ordered[0][1] <= ordered[1][1] <= ordered[2][1] <= ordered[3][1]


def test_rank_biserial_effect_sign():
    negative = ae.rank_biserial_effect([-3.0, -2.0, -1.0])
    positive = ae.rank_biserial_effect([3.0, 2.0, 1.0])
    zero = ae.rank_biserial_effect([0.0, 0.0])
    assert negative < 0
    assert positive > 0
    assert zero == 0.0


def test_bootstrap_ci_contains_mean_for_simple_case():
    diffs = [-2.0, -1.0, 0.0, 1.0, 2.0]
    low, high = ae.bootstrap_mean_ci(diffs, seed=123, samples=400)
    assert low <= ae.mean(diffs) <= high


def test_exact_branch_and_bound_matches_base_tiny_exact():
    config = base.CONFIGS[0]
    tasks = base.generate_instance(config, 50000)
    feasible, costs = base.build_costs(tasks, config)
    exact = ae.exact_branch_and_bound(tasks, feasible, costs, config, timeout_s=5.0)
    base_assignment, base_exact = base.exact_milp_equivalent(tasks, feasible, costs, config)
    assert exact["status"] == "OPTIMAL"
    assert base_assignment is not None
    assert math.isclose(float(exact["cost"]), float(base_exact["total_cost"]), rel_tol=0, abs_tol=1e-9)


def test_scipy_highs_milp_matches_branch_and_bound_tiny_exact():
    config = base.CONFIGS[0]
    tasks = base.generate_instance(config, 50000)
    feasible, costs = base.build_costs(tasks, config)
    branch = ae.exact_branch_and_bound(tasks, feasible, costs, config, timeout_s=5.0)
    milp = ae.exact_scipy_highs_milp(tasks, feasible, costs, config, timeout_s=5.0)
    assert milp["status"] == "OPTIMAL"
    assert math.isclose(float(branch["cost"]), float(milp["cost"]), rel_tol=0, abs_tol=1e-9)


def test_criticality_displacement_metric_shape():
    config = base.CONFIGS[0]
    tasks, feasible, costs, assignments, results, *_ = ae.run_all_methods(config, 50000)
    row = ae.criticality_metrics(config["name"], 50000, ae.QUBO, tasks, costs, assignments[ae.QUBO])
    assert row["scenario"] == config["name"]
    assert row["method"] == ae.QUBO
    assert 0.0 <= float(row["deadline_success_all"]) <= 1.0
    assert 0.0 <= float(row["critical_edge_assignment_rate"]) <= 1.0
    assert 0.0 <= float(row["fraction_critical_tasks_displaced_from_edge"]) <= 1.0


def test_cloud_relief_uses_cloud_and_preserves_rates():
    config = ae.CLOUD_RELIEF_CONFIGS[0]
    tasks, feasible, costs, assignments, results, *_ = ae.run_all_methods(config, 1_100_000)
    row = ae.criticality_metrics(config["name"], 1_100_000, ae.QUBO, tasks, costs, assignments[ae.QUBO])
    assert results[ae.QUBO]["cloud_tasks"] > 0
    assert results[ae.QUBO]["edge_tasks"] > 0
    assert 0.0 <= float(row["critical_edge_assignment_rate"]) <= 1.0
    assert 0.0 <= float(row["critical_cloud_assignment_rate"]) <= 1.0
