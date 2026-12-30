"""The heterogeneous-duration battery must genuinely exercise p_ij != 1
(per destination) and c_i != 1 (per task), and the generalized capacity
mechanism must still agree with independent exact solvers under that
heterogeneity -- not just structurally run without crashing.
"""

from __future__ import annotations

import math

import additional_experiments as ae
import heterogeneous_duration_experiments as het


def test_heterogeneous_instances_genuinely_vary_duration_and_demand():
    config = het.HETEROGENEOUS_CONFIGS[0]
    tasks, feasible, costs = het.build_heterogeneous_instance(config, seed=2_000_000)
    durations = {entry["duration"] for entry in costs.values()}
    demands = {entry["compute_demand"] for entry in costs.values()}
    assert durations == {1, 2, 3}, f"expected local/cloud durations 1-3 to appear, got {durations}"
    assert demands == {1.0, 2.0}, f"expected both compute demands to appear, got {demands}"

    # per-task consistency: a task's own compute_demand must not vary across its own options.
    for task in tasks:
        task_demands = {costs[(task.id, d, s)]["compute_demand"] for d, s in feasible[task.id]}
        assert len(task_demands) == 1, f"task {task.id} has inconsistent compute_demand across its own options"


def test_heterogeneous_options_respect_the_horizon():
    config = het.HETEROGENEOUS_CONFIGS[1]
    tasks, feasible, costs = het.build_heterogeneous_instance(config, seed=2_010_000)
    for task in tasks:
        for destination, slot in feasible[task.id]:
            duration = costs[(task.id, destination, slot)]["duration"]
            assert slot + duration <= config["slots"]


def test_heterogeneous_bnb_and_milp_agree_across_several_seeds():
    config = het.HETEROGENEOUS_CONFIGS[0]  # het_small, 8 tasks: small enough for exact validation
    checked = 0
    for offset in range(5):
        seed = 2_000_000 + offset
        tasks, feasible, costs = het.build_heterogeneous_instance(config, seed)
        branch = ae.exact_branch_and_bound(tasks, feasible, costs, config, timeout_s=20.0)
        milp = ae.exact_scipy_highs_milp(tasks, feasible, costs, config, timeout_s=20.0)
        assert branch["status"] == "OPTIMAL"
        assert milp["status"] == "OPTIMAL"
        assert math.isclose(float(branch["cost"]), float(milp["cost"]), rel_tol=0, abs_tol=1e-6)
        checked += 1
    assert checked == 5


def test_heterogeneous_qubo_feasible_annealing_finds_capacity_feasible_solutions():
    """Not guaranteed in general (annealing is a heuristic), but on these
    moderate-pressure configs QUBO feasible annealing (its repair-biased
    neighborhood, capacity-weighted) should reliably reach zero overflow
    -- a regression guard against a future change silently breaking the
    weighted-capacity generalization."""
    config = het.HETEROGENEOUS_CONFIGS[0]
    feasible_count = 0
    n = 10
    for offset in range(n):
        seed = 2_000_000 + offset
        *_rest, results, _variables, _terms, _runtime = het.run_all_methods_heterogeneous(config, seed)
        r = results["QUBO feasible annealing"]
        if r["local_overflow"] == 0 and r["edge_overflow"] == 0:
            feasible_count += 1
    assert feasible_count / n >= 0.8, f"QUBO feasibility rate too low on heterogeneous instances: {feasible_count}/{n}"
