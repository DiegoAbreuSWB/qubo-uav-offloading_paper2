"""Penalty weights must be documented, justified, and guarded by
regression tests so a future change cannot silently let infeasible
"optimal" solutions through. See PENALTY_ANALYSIS.md for the full
derivation attempt and empirical sensitivity sweep behind these numbers.
"""

from __future__ import annotations

import additional_experiments as ae
import run_article_extended_experiments as base


def make_task(task_id: int, drone_id: int = 0) -> base.Task:
    return base.Task(
        id=task_id, label=f"t{task_id}", drone_id=drone_id, release_slot=0, deadline_slot=10,
        priority=1.0, kind="normal", preferred_edge_slot=0, preferred_edge=0,
    )


def test_default_capacity_penalty_scale_is_backward_compatible():
    """A config without "capacity_penalty_scale" must behave exactly like
    scale=1.0 (i.e. the raw LOCAL/EDGE_CAPACITY_PENALTY constants)."""
    config = {"slots": 1, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    assert "capacity_penalty_scale" not in config
    tasks = [make_task(0), make_task(1)]
    feasible, costs = base.build_costs(tasks, config)
    violating = {0: ("local", 0), 1: ("local", 0)}  # both tasks collide on the same drone/slot
    result = base.evaluate_assignment("check", violating, tasks, costs, config)
    q_cost_only = sum(costs[(t, d, s)]["objective"] for t, (d, s) in violating.items())
    # Single violated cell here, so the flat sum and the per-cell sum-of-squares
    # basis coincide (local_overflow == 1 == local_overflow_sq_sum); asserting
    # against local_overflow_sq_sum explicitly so this keeps testing the actual
    # penalty basis even though it's numerically degenerate in this instance.
    expected_penalty = base.LOCAL_CAPACITY_PENALTY * result["local_overflow_sq_sum"]
    assert result["total_cost"] == q_cost_only + expected_penalty


def test_capacity_penalty_scale_multiplies_the_default_constants():
    config = {"slots": 1, "edge_count": 1, "edge_capacity": 1, "pressure": "medium", "capacity_penalty_scale": 3.0}
    tasks = [make_task(0), make_task(1)]
    feasible, costs = base.build_costs(tasks, config)
    violating = {0: ("local", 0), 1: ("local", 0)}
    result = base.evaluate_assignment("check", violating, tasks, costs, config)
    q_cost_only = sum(costs[(t, d, s)]["objective"] for t, (d, s) in violating.items())
    expected_penalty = 3.0 * base.LOCAL_CAPACITY_PENALTY * result["local_overflow_sq_sum"]
    assert result["total_cost"] == q_cost_only + expected_penalty


def test_overload_configs_use_the_elevated_penalty_scale_from_the_sensitivity_sweep():
    """capacity_penalty_scale=8.0 is large enough that the effective
    penalty covers simultaneous multi-cell violations (exactly the
    Overload batteries' stress condition) -- see PENALTY_ANALYSIS.md Part
    3 for the full sensitivity sweep behind this value."""
    for config in ae.OVERLOAD_CONFIGS:
        assert config["capacity_penalty_scale"] == 8.0, config["name"]


def test_overload_penalty_scale_keeps_qubo_and_sa_capacity_feasible():
    """Regression guard (real pipeline, modest seed sample for speed): at
    the CONFIGURED capacity_penalty_scale=8.0, both QUBO feasible
    annealing and Classical SA reach 100% capacity-feasible solutions on
    this seed sample of Overload-M -- a materially stronger bar than
    >=85%/>=70%, since the penalty formula is mathematically correct and
    8x was chosen specifically to reach
    (near-)100% for both methods, not merely "mostly". A small allowance
    (>=90%) is kept instead of requiring literally 15/15 so an unrelated
    single-seed edge case doesn't make this test flaky. If a future change
    weakens the scale back toward 1x, this must start failing (see the
    canary test below, which proves the assertion has teeth)."""
    config = ae.OVERLOAD_CONFIGS[1]  # overload_medium
    qubo_feasible = 0
    sa_feasible = 0
    n = 15
    for offset in range(n):
        seed = 900_000 + 1 * 10_000 + offset
        _, _, _, _, results, *_ = ae.run_all_methods(config, seed)
        if results[ae.QUBO]["local_overflow"] == 0 and results[ae.QUBO]["edge_overflow"] == 0:
            qubo_feasible += 1
        if results[ae.SA]["local_overflow"] == 0 and results[ae.SA]["edge_overflow"] == 0:
            sa_feasible += 1
    assert qubo_feasible / n >= 0.9, f"QUBO feasibility rate too low: {qubo_feasible}/{n}"
    assert sa_feasible / n >= 0.9, f"SA feasibility rate too low: {sa_feasible}/{n}"


def test_underpowered_penalty_scale_breaks_feasibility_canary():
    """Proves the guard above has teeth: reverting to the OLD default scale
    (1.0, i.e. no elevation) on the same Overload-M scenario reproduces the
    sensitivity sweep's finding that Classical SA becomes essentially never
    capacity-feasible under real deadline pressure. This is the concrete
    "future change silently allows invalid solutions" scenario Fase 3 asks
    to guard against -- if someone removes capacity_penalty_scale from
    OVERLOAD_CONFIGS, test_overload_configs_use_the_elevated_penalty_scale
    fails immediately; this test additionally shows *why* that matters."""
    weak_config = dict(ae.OVERLOAD_CONFIGS[1])
    weak_config["capacity_penalty_scale"] = 1.0  # the old, empirically-insufficient default
    sa_feasible = 0
    n = 15
    for offset in range(n):
        seed = 900_000 + 1 * 10_000 + offset
        _, _, _, _, results, *_ = ae.run_all_methods(weak_config, seed)
        if results[ae.SA]["local_overflow"] == 0 and results[ae.SA]["edge_overflow"] == 0:
            sa_feasible += 1
    assert sa_feasible / n <= 0.2, (
        f"expected the under-penalized (1x) config to reproduce near-zero SA feasibility, got {sa_feasible}/{n} "
        "-- if this now passes with a high rate, the sensitivity finding behind capacity_penalty_scale=8.0 may be stale"
    )
