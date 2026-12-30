"""Temporal semantics (p_ij, occupied interval, horizon).

These tests pin down the following semantics:

- a task with duration p starting at slot k occupies the closed interval
  of slots [k, k+p-1] (p consecutive slots) and completes at slot k+p;
- capacity at a resource (a drone for "local", an edge server for
  "edge_i") is the count of tasks whose occupied interval covers that
  slot, not just the count of tasks that *start* there;
- the horizon is enforced by construction: an option whose processing
  would finish after config["slots"] is never offered as feasible in the
  first place;
- when no destination duration is configured (config without a
  "durations" key), every destination defaults to duration 1 (T1).
"""

from __future__ import annotations

import math

import additional_experiments as ae
import run_article_extended_experiments as base


def make_task(
    task_id: int,
    drone_id: int = 0,
    release_slot: int = 0,
    deadline_slot: int = 10,
    priority: float = 1.0,
    kind: str = "normal",
    preferred_edge_slot: int = 0,
    preferred_edge: int = 0,
) -> base.Task:
    return base.Task(
        id=task_id,
        label=f"task_{task_id}",
        drone_id=drone_id,
        release_slot=release_slot,
        deadline_slot=deadline_slot,
        priority=priority,
        kind=kind,
        preferred_edge_slot=preferred_edge_slot,
        preferred_edge=preferred_edge,
    )


BASE_CONFIG = {"slots": 6, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}


# ---------------------------------------------------------------------------
# T1 - duration defaults to 1 everywhere, reproducing the original formula.
# ---------------------------------------------------------------------------
def test_t1_default_duration_is_one_and_matches_pre_fix_formula():
    config = dict(BASE_CONFIG)
    assert base.task_duration("local", config) == 1
    assert base.task_duration("edge_0", config) == 1
    assert base.task_duration("cloud", config) == 1

    task = make_task(0, release_slot=0, deadline_slot=5)
    cost = base.assignment_cost(task, "local", 2, config["pressure"])
    assert cost["duration"] == 1
    assert cost["completion_slot"] == 3  # slot + 1, exactly the pre-fix hardcoded formula


def test_t1_qubo_size_reduces_to_old_same_slot_formula_when_duration_is_one():
    config = base.CONFIGS[0]  # tiny_exact: no "durations" key -> duration 1 everywhere
    tasks = base.generate_instance(config, seed=50000)
    feasible, costs = base.build_costs(tasks, config)
    variables, terms = base.qubo_size(tasks, feasible, costs, config)

    # Reference: the pre-fix formula, which only ever paired options that
    # share the exact same start slot (valid only because duration was
    # implicitly always 1).
    decision_vars_ref = sum(len(feasible[task.id]) for task in tasks)
    one_hot_ref = sum(len(feasible[task.id]) * (len(feasible[task.id]) + 1) // 2 for task in tasks)
    edge_ref = 0
    for edge_id in range(config["edge_count"]):
        for slot in range(config["slots"]):
            count = sum(1 for task in tasks if (f"edge_{edge_id}", slot) in feasible[task.id])
            edge_ref += count * (count - 1) // 2
    local_ref = 0
    for drone_id in sorted({task.drone_id for task in tasks}):
        for slot in range(config["slots"]):
            count = sum(1 for task in tasks if task.drone_id == drone_id and ("local", slot) in feasible[task.id])
            local_ref += count * (count - 1) // 2

    assert variables == decision_vars_ref
    assert terms == one_hot_ref + edge_ref + local_ref


# ---------------------------------------------------------------------------
# T2 / T3 - a task with duration p occupies exactly p consecutive slots.
# ---------------------------------------------------------------------------
def test_t2_duration_two_occupies_exactly_two_slots():
    usage: dict[tuple[int, int], int] = {}
    base.reserve_capacity(usage, resource_id=7, slot=3, duration=2)
    assert usage == {(7, 3): 1, (7, 4): 1}


def test_t3_duration_three_occupies_exactly_three_slots():
    usage: dict[tuple[int, int], int] = {}
    base.reserve_capacity(usage, resource_id=7, slot=1, duration=3)
    assert usage == {(7, 1): 1, (7, 2): 1, (7, 3): 1}


# ---------------------------------------------------------------------------
# T4 / T5 - overlap detection for multi-slot tasks sharing a resource.
# ---------------------------------------------------------------------------
def test_t4_overlapping_multi_slot_tasks_violate_capacity():
    config = dict(BASE_CONFIG, durations={"local": 2, "edge": 1, "cloud": 1})
    tasks = [make_task(0, drone_id=0, deadline_slot=5), make_task(1, drone_id=0, release_slot=1, deadline_slot=5)]
    feasible, costs = base.build_costs(tasks, config)
    # task 0 occupies {0,1}; task 1 occupies {1,2}: they overlap at slot 1.
    assignment = {0: ("local", 0), 1: ("local", 1)}
    result = base.evaluate_assignment("check", assignment, tasks, costs, config)
    assert result["local_overflow"] == 1


def test_t5_sequential_multi_slot_tasks_do_not_overlap():
    config = dict(BASE_CONFIG, durations={"local": 2, "edge": 1, "cloud": 1})
    tasks = [make_task(0, drone_id=0, deadline_slot=5), make_task(1, drone_id=0, deadline_slot=5)]
    feasible, costs = base.build_costs(tasks, config)
    # task 0 occupies {0,1}; task 1 occupies {2,3}: no overlap.
    assignment = {0: ("local", 0), 1: ("local", 2)}
    result = base.evaluate_assignment("check", assignment, tasks, costs, config)
    assert result["local_overflow"] == 0


# ---------------------------------------------------------------------------
# T6 - destination-dependent duration (local/edge/cloud differ).
# ---------------------------------------------------------------------------
def test_t6_destination_dependent_duration():
    config = dict(BASE_CONFIG, durations={"local": 2, "edge": 1, "cloud": 3})
    assert base.task_duration("local", config) == 2
    assert base.task_duration("edge_0", config) == 1
    assert base.task_duration("cloud", config) == 3

    task = make_task(0, release_slot=0, deadline_slot=10)
    local_cost = base.assignment_cost(task, "local", 0, config["pressure"], base.task_duration("local", config))
    edge_cost = base.assignment_cost(task, "edge_0", 0, config["pressure"], base.task_duration("edge_0", config))
    cloud_cost = base.assignment_cost(task, "cloud", 0, config["pressure"], base.task_duration("cloud", config))
    assert local_cost["completion_slot"] == 2
    assert edge_cost["completion_slot"] == 1
    assert cloud_cost["completion_slot"] == 3


# ---------------------------------------------------------------------------
# T7 - deadline satisfaction is computed from completion_slot = slot + duration.
# ---------------------------------------------------------------------------
def test_t7_deadline_ok_uses_completion_slot():
    task = make_task(0, release_slot=0, deadline_slot=3)
    late = base.assignment_cost(task, "local", 2, "medium", duration=2)  # completion 4 > 3
    on_time = base.assignment_cost(task, "local", 1, "medium", duration=2)  # completion 3 <= 3
    assert late["deadline_ok"] is False
    assert on_time["deadline_ok"] is True


# ---------------------------------------------------------------------------
# T8 - waiting time (start delay) stays correct and independent of duration.
# ---------------------------------------------------------------------------
def test_t8_waiting_time_independent_of_duration():
    task = make_task(0, release_slot=1, deadline_slot=20)  # deadline far away: never binds
    slot = 4
    cost_p1 = base.assignment_cost(task, "local", slot, "medium", duration=1)
    cost_p3 = base.assignment_cost(task, "local", slot, "medium", duration=3)
    # start_delay = slot - release_slot does not depend on duration, and with
    # a distant deadline neither option is late, so the objective (which is
    # base_cost(start_delay) + deadline_penalty(lateness)) must match exactly.
    assert cost_p1["deadline_ok"] and cost_p3["deadline_ok"]
    assert cost_p1["objective"] == cost_p3["objective"]


# ---------------------------------------------------------------------------
# T9 - horizon boundary: options that would finish beyond the horizon are
# never offered as feasible (Fase 1, Option A).
# ---------------------------------------------------------------------------
def test_t9_options_finishing_past_horizon_are_excluded():
    config = dict(BASE_CONFIG, slots=4, durations={"local": 2, "edge": 1, "cloud": 1})
    task = make_task(0, release_slot=3, deadline_slot=4)  # only slot 3 is reachable
    feasible, costs = base.build_costs([task], config)
    # local has duration 2: starting at slot 3 would finish at slot 5 > horizon(4).
    assert ("local", 3) not in feasible[0]
    # edge has duration 1: starting at slot 3 finishes exactly at the horizon.
    assert ("edge_0", 3) in feasible[0]
    for destination, slot in feasible[0]:
        assert slot + costs[(0, destination, slot)]["duration"] <= config["slots"]


# ---------------------------------------------------------------------------
# T10 - MILP, branch-and-bound and the feasibility checker (evaluate_assignment)
# agree once capacity is interval-based.
# ---------------------------------------------------------------------------
def test_t10_milp_bnb_and_feasibility_checker_agree_with_multi_slot_durations():
    config = dict(base.CONFIGS[0], durations={"local": 2, "edge": 1, "cloud": 1})
    tasks = base.generate_instance(config, seed=50000)
    feasible, costs = base.build_costs(tasks, config)

    branch = ae.exact_branch_and_bound(tasks, feasible, costs, config, timeout_s=10.0)
    milp = ae.exact_scipy_highs_milp(tasks, feasible, costs, config, timeout_s=10.0)

    assert branch["status"] == "OPTIMAL"
    assert milp["status"] == "OPTIMAL"
    assert math.isclose(float(branch["cost"]), float(milp["cost"]), rel_tol=0, abs_tol=1e-6)

    checked = base.evaluate_assignment("exact", branch["assignment"], tasks, costs, config)
    assert checked["local_overflow"] == 0
    assert checked["edge_overflow"] == 0
    assert math.isclose(checked["total_cost"], float(branch["cost"]), rel_tol=0, abs_tol=1e-6)


def test_t10b_hand_verifiable_two_task_optimum_with_multi_slot_durations():
    """Fully hand-constructed instance (synthetic cost table, not the
    realistic cost formula) whose optimum can be verified by inspection.

    - task 0: local@slot0 costs 10 and occupies {0,1}; edge@slot0 costs 50.
    - task 1: local@slot0 costs 10 (occupies {0,1}); local@slot1 costs 15
      (occupies {1,2}); edge@slot0 costs 40.
    - local capacity is 1 (single drone): any two local choices whose
      intervals overlap are infeasible; edge capacity is 1 too.

    By hand: {local@0, local@0} and {local@0, local@1} both overlap at a
    shared slot on the same drone -> infeasible. {edge@0, edge@0} overlaps
    at the edge server -> infeasible. The only conflict-free combinations
    pair one task on "local" with the other on "edge_0"; the cheapest is
    task0=local@0 (10) + task1=edge_0@0 (40) = 50, which is the unique
    optimum.
    """
    config = {"slots": 4, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    tasks = [make_task(0, drone_id=0, deadline_slot=10), make_task(1, drone_id=0, deadline_slot=10)]
    feasible = {
        0: [("local", 0), ("edge_0", 0)],
        1: [("local", 0), ("local", 1), ("edge_0", 0)],
    }

    def entry(slot: int, duration: int, objective: float) -> dict:
        return {
            "slot": slot,
            "completion_slot": slot + duration,
            "duration": duration,
            "objective": objective,
            "deadline_ok": True,
        }

    costs = {
        (0, "local", 0): entry(0, 2, 10.0),
        (0, "edge_0", 0): entry(0, 1, 50.0),
        (1, "local", 0): entry(0, 2, 10.0),
        (1, "local", 1): entry(1, 2, 15.0),
        (1, "edge_0", 0): entry(0, 1, 40.0),
    }

    branch = ae.exact_branch_and_bound(tasks, feasible, costs, config, timeout_s=5.0)
    milp = ae.exact_scipy_highs_milp(tasks, feasible, costs, config, timeout_s=5.0)

    assert branch["status"] == "OPTIMAL"
    assert math.isclose(float(branch["cost"]), 50.0, rel_tol=0, abs_tol=1e-9)
    assert branch["assignment"] == {0: ("local", 0), 1: ("edge_0", 0)}

    assert milp["status"] == "OPTIMAL"
    assert math.isclose(float(milp["cost"]), 50.0, rel_tol=0, abs_tol=1e-9)

    checked = base.evaluate_assignment("exact", branch["assignment"], tasks, costs, config)
    assert checked["local_overflow"] == 0
    assert checked["edge_overflow"] == 0
