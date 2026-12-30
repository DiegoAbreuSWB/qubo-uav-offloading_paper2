"""Explicit slack-expanded QUBO vs. the constrained assignment model and
the exact solvers (branch-and-bound, SciPy/HiGHS MILP).

Q7-Q8 (QUBO-at-the-optimum agrees with MILP) are checked on tiny_exact
across 50 seeds, since materializing slack variables makes brute-forcing
the *entire* QUBO for a full scenario config intractable (dozens of
assignment variables plus a dozen-plus slack bits). Q9's stronger claim
(the QUBO's own global minimum, found by exhaustive search with no
outside help, decodes to the same cost as MILP/B&B) is checked on
hand-built micro-instances small enough (n_total <= 16) to brute-force
completely.
"""

from __future__ import annotations

import math

import additional_experiments as ae
import qubo_builder as qb
import run_article_extended_experiments as base


TINY = base.CONFIGS[0]


def _tiny_instance(seed: int):
    tasks = base.generate_instance(TINY, seed)
    feasible, costs = base.build_costs(tasks, TINY)
    model = qb.build_qubo(tasks, feasible, costs, TINY)
    return tasks, feasible, costs, model


# ---------------------------------------------------------------------------
# Q1 / Q2 - a feasible solution has zero penalty, and its QUBO energy equals
# the original assignment cost exactly (offset = 0 for this construction).
# ---------------------------------------------------------------------------
def test_q1_q2_feasible_solution_has_zero_penalty_and_matches_original_cost():
    tasks, feasible, costs, model = _tiny_instance(seed=50000)
    milp = ae.exact_scipy_highs_milp(tasks, feasible, costs, TINY, timeout_s=10.0)
    assert milp["status"] == "OPTIMAL"

    u = qb.assignment_to_u(model, tasks, milp["assignment"], costs)
    energy = model.energy(u)
    q_cost_only = sum(costs[(task_id, d, s)]["objective"] for task_id, (d, s) in milp["assignment"].items())

    assert math.isclose(energy, q_cost_only, rel_tol=0, abs_tol=1e-6)
    assert math.isclose(energy, float(milp["cost"]), rel_tol=0, abs_tol=1e-6)
    # zero penalty, by definition of "energy equals the pure linear cost".
    penalty_component = energy - q_cost_only
    assert math.isclose(penalty_component, 0.0, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# Q3 - a one-hot violation is penalized.
# ---------------------------------------------------------------------------
def test_q3_one_hot_violation_is_penalized():
    tasks, feasible, costs, model = _tiny_instance(seed=50000)
    milp = ae.exact_scipy_highs_milp(tasks, feasible, costs, TINY, timeout_s=10.0)
    u = qb.assignment_to_u(model, tasks, milp["assignment"], costs)
    baseline_energy = model.energy(u)

    # Break one-hot for task 0: also select a second option (if it has one).
    task0_options = [key for key in model.var_index if key[0] == tasks[0].id]
    assert len(task0_options) >= 2
    already_on = [key for key in task0_options if u[model.var_index[key]] == 1][0]
    other = next(key for key in task0_options if key != already_on)
    violated = list(u)
    violated[model.var_index[other]] = 1  # now task 0 has 2 selected options
    violated_energy = model.energy(violated)

    assert violated_energy > baseline_energy + 1e-6


# ---------------------------------------------------------------------------
# Q4 - a local-capacity violation is penalized.
# ---------------------------------------------------------------------------
def test_q4_local_capacity_violation_is_penalized():
    t0 = base.Task(0, "t0", drone_id=0, release_slot=0, deadline_slot=5, priority=1.0, kind="normal", preferred_edge_slot=0, preferred_edge=0)
    t1 = base.Task(1, "t1", drone_id=0, release_slot=0, deadline_slot=5, priority=1.0, kind="normal", preferred_edge_slot=0, preferred_edge=0)
    config = {"slots": 2, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    tasks = [t0, t1]
    feasible, costs = base.build_costs(tasks, config)
    model = qb.build_qubo(tasks, feasible, costs, config)

    feasible_assignment = {0: ("local", 0), 1: ("edge_0", 0)}
    u_feasible = qb.assignment_to_u(model, tasks, feasible_assignment, costs)
    feasible_energy = model.energy(u_feasible)

    violating_assignment = {0: ("local", 0), 1: ("local", 0)}  # both on the same drone, same slot
    u_violating = [0] * model.n_total
    for task_id, (destination, slot) in violating_assignment.items():
        u_violating[model.var_index[(task_id, destination, slot)]] = 1
    # any slack choice: try all combinations of the (drone=0, slot=0) local slack bits.
    best_violating_energy = min(
        model.energy(_with_slack_bits(u_violating, model, "local", 0, 0, bits))
        for bits in _all_bit_patterns(model.penalties["_nbits"][("local", 0, 0)])
    )

    assert best_violating_energy > feasible_energy + 1e-6


# ---------------------------------------------------------------------------
# Q5 - an edge-capacity violation is penalized.
# ---------------------------------------------------------------------------
def test_q5_edge_capacity_violation_is_penalized():
    t0 = base.Task(0, "t0", drone_id=0, release_slot=0, deadline_slot=5, priority=1.0, kind="normal", preferred_edge_slot=0, preferred_edge=0)
    t1 = base.Task(1, "t1", drone_id=1, release_slot=0, deadline_slot=5, priority=1.0, kind="normal", preferred_edge_slot=0, preferred_edge=0)
    config = {"slots": 2, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    tasks = [t0, t1]
    feasible, costs = base.build_costs(tasks, config)
    model = qb.build_qubo(tasks, feasible, costs, config)

    feasible_assignment = {0: ("edge_0", 0), 1: ("local", 0)}
    u_feasible = qb.assignment_to_u(model, tasks, feasible_assignment, costs)
    feasible_energy = model.energy(u_feasible)

    violating_assignment = {0: ("edge_0", 0), 1: ("edge_0", 0)}  # both compete for the single edge slot
    u_violating = [0] * model.n_total
    for task_id, (destination, slot) in violating_assignment.items():
        u_violating[model.var_index[(task_id, destination, slot)]] = 1
    best_violating_energy = min(
        model.energy(_with_slack_bits(u_violating, model, "edge", 0, 0, bits))
        for bits in _all_bit_patterns(model.penalties["_nbits"][("edge", 0, 0)])
    )

    assert best_violating_energy > feasible_energy + 1e-6


# ---------------------------------------------------------------------------
# Q6 - a bandwidth violation is penalized (standalone: Task has no s_i field
# in the live pipeline, so this exercises the Q_bw formula in isolation with
# hand-supplied bandwidth data -- see qubo_builder.py module docstring and
# QUBO_VALIDATION_REPORT.md for why bandwidth cannot be validated against
# the live scenario generator).
# ---------------------------------------------------------------------------
def test_q6_bandwidth_violation_is_penalized():
    t0 = base.Task(0, "t0", drone_id=0, release_slot=0, deadline_slot=5, priority=1.0, kind="normal", preferred_edge_slot=0, preferred_edge=0)
    t1 = base.Task(1, "t1", drone_id=1, release_slot=0, deadline_slot=5, priority=1.0, kind="normal", preferred_edge_slot=0, preferred_edge=0)
    config = {"slots": 1, "edge_count": 1, "edge_capacity": 2, "pressure": "medium"}
    tasks = [t0, t1]
    feasible, costs = base.build_costs(tasks, config)
    bandwidth = qb.BandwidthSpec(size={0: 6.0, 1: 6.0}, capacity={(0, 0): 10.0})
    model = qb.build_qubo(tasks, feasible, costs, config, bandwidth=bandwidth)
    assert model.n_slack_bw > 0

    # Both tasks fit edge capacity (2) but together exceed bandwidth capacity (10 < 6+6=12).
    assignment = {0: ("edge_0", 0), 1: ("edge_0", 0)}
    u = [0] * model.n_total
    for task_id, (destination, slot) in assignment.items():
        u[model.var_index[(task_id, destination, slot)]] = 1
    nbits = model.penalties["_nbits"][("bw", 0, 0)]
    best_energy = min(model.energy(_with_slack_bits(u, model, "bw", 0, 0, bits)) for bits in _all_bit_patterns(nbits))

    q_cost_only = sum(costs[(task_id, d, s)]["objective"] for task_id, (d, s) in assignment.items())
    assert best_energy > q_cost_only + 1e-6


# ---------------------------------------------------------------------------
# Q7 / Q8 - the QUBO energy at the MILP optimum equals the MILP optimal cost,
# repeated across 50 tiny_exact seeds.
# ---------------------------------------------------------------------------
def test_q7_q8_qubo_energy_at_milp_optimum_matches_milp_across_50_seeds():
    mismatches = []
    for offset in range(50):
        seed = 50_000 + offset
        tasks, feasible, costs, model = _tiny_instance(seed)
        milp = ae.exact_scipy_highs_milp(tasks, feasible, costs, TINY, timeout_s=10.0)
        assert milp["status"] == "OPTIMAL", f"seed {seed}: MILP did not solve to optimality"
        u = qb.assignment_to_u(model, tasks, milp["assignment"], costs)
        energy = model.energy(u)
        if not math.isclose(energy, float(milp["cost"]), rel_tol=0, abs_tol=1e-6):
            mismatches.append((seed, energy, milp["cost"]))
    assert not mismatches, f"QUBO/MILP mismatches: {mismatches}"


# ---------------------------------------------------------------------------
# Q9 - on hand-built micro-instances small enough to brute-force the whole
# QUBO, its own global minimum (found by exhaustive search, no MILP/B&B
# involved) decodes to the same objective as branch-and-bound and MILP.
# ---------------------------------------------------------------------------
def _micro_instance(n_tasks: int, slots: int, edge_capacity: int, seed: int):
    config = {"slots": slots, "edge_count": 1, "edge_capacity": edge_capacity, "pressure": "medium"}
    tasks = base.generate_instance(dict(TINY, tasks=n_tasks, critical=max(1, n_tasks // 2), slots=slots, edge_count=1, edge_capacity=edge_capacity), seed)
    feasible, costs = base.build_costs(tasks, config)
    return tasks, feasible, costs, config


def test_q9_brute_force_qubo_optimum_matches_milp_and_bnb_on_micro_instances():
    checked = 0
    for seed in (1, 2, 3, 4, 5):
        tasks, feasible, costs, config = _micro_instance(n_tasks=2, slots=2, edge_capacity=1, seed=seed)
        model = qb.build_qubo(tasks, feasible, costs, config)
        assert model.n_total <= 20, f"seed {seed}: n_total={model.n_total} unexpectedly large for a micro-instance"

        branch = ae.exact_branch_and_bound(tasks, feasible, costs, config, timeout_s=10.0)
        milp = ae.exact_scipy_highs_milp(tasks, feasible, costs, config, timeout_s=10.0)
        assert branch["status"] == "OPTIMAL" and milp["status"] == "OPTIMAL"
        assert math.isclose(float(branch["cost"]), float(milp["cost"]), rel_tol=0, abs_tol=1e-6)

        best_u, best_energy = qb.brute_force_minimize(model)
        decoded = model.decode(best_u)
        assert decoded is not None, f"seed {seed}: brute-force QUBO optimum violates one-hot"
        decoded_cost = sum(costs[(task_id, d, s)]["objective"] for task_id, (d, s) in decoded.items())

        assert math.isclose(decoded_cost, float(milp["cost"]), rel_tol=0, abs_tol=1e-6), (
            f"seed {seed}: brute-force QUBO optimum ({decoded_cost}) != MILP optimum ({milp['cost']})"
        )
        assert math.isclose(best_energy, float(milp["cost"]), rel_tol=0, abs_tol=1e-6), (
            f"seed {seed}: brute-force QUBO energy ({best_energy}) != MILP optimum ({milp['cost']}) "
            "-- the penalty weights may not be large enough"
        )
        checked += 1
    assert checked == 5


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _all_bit_patterns(nbits: int):
    for bits in range(2**nbits):
        yield [(bits >> b) & 1 for b in range(nbits)]


def _with_slack_bits(u: list[int], model: qb.QUBOModel, kind: str, resource_id: int, slot: int, bits: list[int]) -> list[int]:
    out = list(u)
    for bit, value in enumerate(bits):
        out[model.slack_index[(kind, resource_id, slot, bit)]] = value
    return out
