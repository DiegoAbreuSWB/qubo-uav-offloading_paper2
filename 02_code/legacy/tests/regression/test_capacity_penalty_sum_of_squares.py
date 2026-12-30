"""evaluate_assignment() computes the capacity penalty as the formal
QUBO's M * sum_cell (overflow_cell)^2 -- one square PER (resource, slot)
cell, matching Q_loc/Q_edge in qubo_builder.build_qubo() -- rather than
M * (sum_cell overflow_cell)^2, one square around the FLAT TOTAL overflow
across every cell. The two coincide only when at most one cell is
simultaneously violated; squaring the flat total instead creates spurious
cross terms between independent violations (two cells each with overflow
1 would give (1+1)^2=4 instead of the correct 1^2+1^2=2).

These tests pin this behaviour (tests A-E) and cross-check it directly
against the explicit slack-expanded QUBO (qubo_builder.build_qubo) on a
hand-built micro-instance, not just against a reimplementation of the
same formula.
"""

from __future__ import annotations

import qubo_builder as qb
import run_article_extended_experiments as base


def make_task(task_id: int, drone_id: int = 0) -> base.Task:
    return base.Task(
        id=task_id, label=f"t{task_id}", drone_id=drone_id, release_slot=0, deadline_slot=10,
        priority=1.0, kind="normal", preferred_edge_slot=0, preferred_edge=0,
    )


def old_buggy_penalty(overflow_by_cell: list[int], weight: float) -> float:
    """The pre-fix formula, reproduced standalone (not imported -- it no
    longer exists in evaluate_assignment) purely so tests can show exactly
    how far it diverges from the corrected implementation."""
    return weight * (sum(overflow_by_cell)) ** 2


def test_a_single_violation_old_and_new_formulas_agree():
    """A: with only one violated cell, (sum overflow)^2 == sum(overflow^2)
    trivially -- the old and new formulas must produce identical penalties."""
    config = {"slots": 1, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    tasks = [make_task(0, drone_id=0), make_task(1, drone_id=0)]
    feasible, costs = base.build_costs(tasks, config)
    assignment = {0: ("local", 0), 1: ("local", 0)}
    result = base.evaluate_assignment("check", assignment, tasks, costs, config)
    assert result["local_overflow"] == 1
    assert result["local_overflow_sq_sum"] == 1
    old = old_buggy_penalty([1], base.LOCAL_CAPACITY_PENALTY)
    new = base.LOCAL_CAPACITY_PENALTY * result["local_overflow_sq_sum"]
    assert old == new == base.LOCAL_CAPACITY_PENALTY


def test_b_two_independent_violations_old_and_new_formulas_diverge():
    """B: two independent single-unit overflows (different drones) must be
    penalized as 1^2 + 1^2 = 2, not (1+1)^2 = 4. The old formula and the new
    formula must now disagree, and the new one must equal 2."""
    config = {"slots": 1, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    tasks = [make_task(0, drone_id=0), make_task(1, drone_id=0), make_task(2, drone_id=1), make_task(3, drone_id=1)]
    feasible, costs = base.build_costs(tasks, config)
    assignment = {0: ("local", 0), 1: ("local", 0), 2: ("local", 0), 3: ("local", 0)}
    result = base.evaluate_assignment("check", assignment, tasks, costs, config)
    assert result["local_overflow"] == 2  # flat sum: 1 (drone 0) + 1 (drone 1)
    assert result["local_overflow_sq_sum"] == 2  # 1^2 + 1^2, the correct basis
    old = old_buggy_penalty([1, 1], base.LOCAL_CAPACITY_PENALTY)
    new = base.LOCAL_CAPACITY_PENALTY * result["local_overflow_sq_sum"]
    assert old == 4 * base.LOCAL_CAPACITY_PENALTY
    assert new == 2 * base.LOCAL_CAPACITY_PENALTY
    assert old != new
    q_cost_only = sum(costs[(t, d, s)]["objective"] for t, (d, s) in assignment.items())
    assert result["total_cost"] == q_cost_only + new


def test_b2_two_independent_violations_match_the_formal_qubo_energy():
    """Cross-check B against qubo_builder.build_qubo's Q_loc directly, not
    against a reimplementation of the same arithmetic: manually encode u
    with the assignment bits set and every slack bit left at 0 (slack=0
    means the quadratic form (load - capacity + 0)^2 is evaluated exactly at
    the true, possibly-infeasible load), then compare model.energy(u)'s
    capacity contribution to evaluate_assignment's fixed penalty."""
    config = {"slots": 1, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    tasks = [make_task(0, drone_id=0), make_task(1, drone_id=0), make_task(2, drone_id=1), make_task(3, drone_id=1)]
    feasible, costs = base.build_costs(tasks, config)
    assignment = {0: ("local", 0), 1: ("local", 0), 2: ("local", 0), 3: ("local", 0)}

    model = qb.build_qubo(tasks, feasible, costs, config, penalties={"A": 0.0, "M_loc": 1.0, "M_edge": 0.0, "M_bw": 0.0})
    u = [0] * model.n_total
    for task_id, (destination, slot) in assignment.items():
        u[model.var_index[(task_id, destination, slot)]] = 1
    # slack bits stay 0 -- Q_loc's (load - capacity + slack)^2 becomes exactly (load-capacity)^2 per cell
    formal_energy = model.energy(u)  # A=0, M_edge=0, M_bw=0 above isolates Q_cost + Q_loc
    q_cost_only = sum(costs[key]["objective"] for key in assignment_keys(assignment))
    formal_capacity_penalty = formal_energy - q_cost_only
    assert formal_capacity_penalty == 2.0  # M_loc=1.0 * (1^2 + 1^2)

    result = base.evaluate_assignment("check", assignment, tasks, costs, config)
    fixed_penalty_at_m_loc_1 = result["local_overflow_sq_sum"] * 1.0
    assert fixed_penalty_at_m_loc_1 == formal_capacity_penalty


def assignment_keys(assignment: dict[int, tuple[str, int]]):
    return [(task_id, destination, slot) for task_id, (destination, slot) in assignment.items()]


def test_c_feasible_solution_has_zero_capacity_penalty():
    """C: no cell exceeds capacity => both overflow sums, and therefore the
    whole capacity penalty, must be exactly zero."""
    config = {"slots": 1, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    tasks = [make_task(0, drone_id=0), make_task(1, drone_id=1)]
    feasible, costs = base.build_costs(tasks, config)
    assignment = {0: ("local", 0), 1: ("local", 0)}  # different drones -> different cells, no overflow
    result = base.evaluate_assignment("check", assignment, tasks, costs, config)
    assert result["local_overflow"] == 0
    assert result["local_overflow_sq_sum"] == 0
    q_cost_only = sum(costs[(t, d, s)]["objective"] for t, (d, s) in assignment.items())
    assert result["total_cost"] == q_cost_only


def test_d_single_cell_overflow_of_two_is_penalized_proportional_to_four():
    """D: three tasks stacked on the same (drone, slot) with capacity 1
    gives overflow=2 in a single cell; the penalty must scale with 2^2=4,
    not with 2 (linear) or with the flat-sum-squared formula (which would
    coincide here anyway, since there's only one cell -- this specifically
    pins the *magnitude* being quadratic in the per-cell overflow)."""
    config = {"slots": 1, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    tasks = [make_task(0, drone_id=0), make_task(1, drone_id=0), make_task(2, drone_id=0)]
    feasible, costs = base.build_costs(tasks, config)
    assignment = {0: ("local", 0), 1: ("local", 0), 2: ("local", 0)}
    result = base.evaluate_assignment("check", assignment, tasks, costs, config)
    assert result["local_overflow"] == 2  # 3 tasks - capacity 1
    assert result["local_overflow_sq_sum"] == 4  # 2^2, one cell
    q_cost_only = sum(costs[(t, d, s)]["objective"] for t, (d, s) in assignment.items())
    assert result["total_cost"] == q_cost_only + 4 * base.LOCAL_CAPACITY_PENALTY


def test_e_two_cells_with_overflow_one_each_sum_to_two_not_four():
    """E: restates B directly in the terms the correction brief asked for --
    two cells each with overflow 1 must give 1^2+1^2=2, not (1+1)^2=4."""
    config = {"slots": 1, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    tasks = [make_task(0, drone_id=0), make_task(1, drone_id=0), make_task(2, drone_id=1), make_task(3, drone_id=1)]
    feasible, costs = base.build_costs(tasks, config)
    assignment = {0: ("local", 0), 1: ("local", 0), 2: ("local", 0), 3: ("local", 0)}
    result = base.evaluate_assignment("check", assignment, tasks, costs, config)
    assert result["local_overflow_sq_sum"] == 2
    assert result["local_overflow_sq_sum"] != result["local_overflow"] ** 2  # 2 != 4


def test_fixed_penalty_equals_full_qubo_energy_minimized_over_slack():
    """A precise characterization of what evaluate_assignment's capacity
    penalty actually IS, relative to the full slack-expanded QUBO -- not
    just numerically consistent on one hand-picked case, but provably the
    slack-minimized energy.

    For a fixed assignment x, Q_loc/Q_edge's per-cell term is
    M*(load - capacity + slack)^2 with slack ranging over its full binary
    register domain [0, 2^nbits - 1]. Since load and capacity are fixed:
      - if load <= capacity, the minimum over slack is 0, at slack = capacity-load
        (achievable because nbits is sized to represent exactly capacity's range)
      - if load > capacity, (load-capacity) > 0 and slack >= 0, so every extra
        unit of slack only increases the term -- the minimum is at slack=0,
        giving exactly (load-capacity)^2 = overflow^2, matching what
        evaluate_assignment computes per cell.

    So min_slack Q(x, slack) == evaluate_assignment(x)'s penalty, cell by
    cell, for BOTH feasible and infeasible cells -- i.e. the heuristic
    objective is exactly the full QUBO energy already minimized over the
    slack variables it doesn't materialize, not merely "a similar-looking
    formula". A (sum overflow)^2 formula (squaring the flat total instead
    of per cell) has no such slack-minimization interpretation once 2+
    cells are simultaneously infeasible.

    Verified here by brute-forcing every slack bit combination (not just
    slack=0) on a mixed feasible/infeasible two-cell instance.
    """
    config = {"slots": 1, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    tasks = [make_task(0, drone_id=0), make_task(1, drone_id=0), make_task(2, drone_id=1)]
    feasible, costs = base.build_costs(tasks, config)
    # drone 0: 2 tasks -> load=2 > capacity=1 (infeasible cell); drone 1: 1 task -> load=1 == capacity (feasible cell)
    assignment = {0: ("local", 0), 1: ("local", 0), 2: ("local", 0)}

    model = qb.build_qubo(tasks, feasible, costs, config, penalties={"A": 0.0, "M_loc": 1.0, "M_edge": 0.0, "M_bw": 0.0})
    u_base = [0] * model.n_total
    for task_id, (destination, slot) in assignment.items():
        u_base[model.var_index[(task_id, destination, slot)]] = 1

    slack_bits = sorted(k for k in model.slack_index if k[0] == "local")
    assert len(slack_bits) >= 1  # local_capacity=1 needs >=1 slack bit per cell

    import itertools as it
    best_energy = None
    for combo in it.product((0, 1), repeat=len(slack_bits)):
        u = list(u_base)
        for bit_key, value in zip(slack_bits, combo):
            u[model.slack_index[bit_key]] = value
        energy = model.energy(u)
        if best_energy is None or energy < best_energy:
            best_energy = energy

    q_cost_only = sum(costs[key]["objective"] for key in assignment_keys(assignment))
    min_slack_capacity_penalty = best_energy - q_cost_only

    result = base.evaluate_assignment("check", assignment, tasks, costs, config)
    fixed_penalty_at_m_loc_1 = result["local_overflow_sq_sum"] * 1.0
    assert fixed_penalty_at_m_loc_1 == 1.0  # only the drone-0 cell overflows, by 1 -> 1^2
    assert min_slack_capacity_penalty == fixed_penalty_at_m_loc_1


def test_edge_capacity_penalty_also_uses_sum_of_squares_per_cell():
    """Same bug existed symmetrically for edge capacity (EDGE_CAPACITY_PENALTY
    * edge_overflow**2); confirm the fix applies there too, using two
    independently-overflowing edges."""
    config = {"slots": 1, "edge_count": 2, "edge_capacity": 1, "pressure": "medium"}
    tasks = [make_task(0), make_task(1), make_task(2), make_task(3)]
    feasible, costs = base.build_costs(tasks, config)
    assignment = {0: ("edge_0", 0), 1: ("edge_0", 0), 2: ("edge_1", 0), 3: ("edge_1", 0)}
    result = base.evaluate_assignment("check", assignment, tasks, costs, config)
    assert result["edge_overflow"] == 2
    assert result["edge_overflow_sq_sum"] == 2
    q_cost_only = sum(costs[(t, d, s)]["objective"] for t, (d, s) in assignment.items())
    assert result["total_cost"] == q_cost_only + 2 * base.EDGE_CAPACITY_PENALTY


def test_same_resource_different_slots_each_overflowing_by_one_sums_to_two_not_four():
    """The multi-cell case tested above (test_b/test_e) varies the
    RESOURCE (different drones) while holding slot fixed. This test
    instead holds the resource fixed (single drone) and varies the SLOT:
    two different slots on the same drone, each with a one-unit overflow,
    must still be penalized as 1^2+1^2=2, not (1+1)^2=4 -- confirming the
    penalty is genuinely per-(resource,slot) cell, not merely per-resource
    (which would coincidentally look correct in
    test_b/test_e's different-drone setup but fail here if the
    implementation grouped by drone alone instead of by (drone, slot))."""
    config = {"slots": 2, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    tasks = [make_task(0, drone_id=0), make_task(1, drone_id=0), make_task(2, drone_id=0), make_task(3, drone_id=0)]
    feasible, costs = base.build_costs(tasks, config)
    # drone 0, slot 0: tasks 0,1 (load=2>capacity=1); drone 0, slot 1: tasks 2,3 (load=2>capacity=1)
    assignment = {0: ("local", 0), 1: ("local", 0), 2: ("local", 1), 3: ("local", 1)}
    result = base.evaluate_assignment("check", assignment, tasks, costs, config)
    assert result["local_overflow"] == 2  # flat sum: 1 (slot 0) + 1 (slot 1)
    assert result["local_overflow_sq_sum"] == 2  # 1^2 + 1^2, the correct basis
    assert result["local_overflow_sq_sum"] != result["local_overflow"] ** 2  # 2 != 4
    q_cost_only = sum(costs[(t, d, s)]["objective"] for t, (d, s) in assignment.items())
    assert result["total_cost"] == q_cost_only + 2 * base.LOCAL_CAPACITY_PENALTY
