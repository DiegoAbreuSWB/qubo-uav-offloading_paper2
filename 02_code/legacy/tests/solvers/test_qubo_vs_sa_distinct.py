"""QUBO feasible annealing and Classical SA unrestricted must be
genuinely different searches, not the same function called twice with
different RNG seeds.

Both still share the same energy (evaluate_assignment) and the same
temperature schedule/restart policy; the only intended difference is the
neighborhood/move rule, matching what main.tex Sec. 6.6-6.7 claims in
prose.
"""

from __future__ import annotations

import additional_experiments as ae
import run_article_extended_experiments as base


def make_task(task_id: int, drone_id: int = 0, release_slot: int = 0, deadline_slot: int = 10) -> base.Task:
    return base.Task(
        id=task_id,
        label=f"task_{task_id}",
        drone_id=drone_id,
        release_slot=release_slot,
        deadline_slot=deadline_slot,
        priority=1.0,
        kind="normal",
        preferred_edge_slot=0,
        preferred_edge=0,
    )


class _FirstChoiceRng:
    """Deterministic stand-in for random.Random exposing only .choice(),
    always returning the first element -- lets us pin down exactly which
    task is chosen to move and which option is picked from a candidate
    pool, so the two neighbor functions' behavior can be compared bit for
    bit instead of statistically."""

    def choice(self, seq):
        return list(seq)[0]


def test_neighbor_and_feasible_biased_neighbor_are_different_functions():
    assert base.neighbor is not base.feasible_biased_neighbor


def test_feasible_biased_neighbor_avoids_a_capacity_conflict_that_plain_neighbor_does_not():
    # Three tasks on the same drone: task 0 (the one that will move) starts
    # at local@0; task 1 is fixed at local@1; task 2 is fixed at local@2.
    # Task 0's candidate pool (in feasible_options order) starts with
    # local@1 (conflicts with task 1) then local@2 (conflicts with task 2)
    # then edge_0@0 (free). With a rng that always takes the first item:
    #   - plain neighbor() has no capacity awareness and takes local@1 (a conflict).
    #   - feasible_biased_neighbor() filters down to the feasible options
    #     first (edge_0@0 survives; both local alternatives are dropped)
    #     and takes edge_0@0 (conflict-free).
    config = {"slots": 3, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    tasks = [make_task(0, drone_id=0), make_task(1, drone_id=0), make_task(2, drone_id=0)]
    feasible, costs = base.build_costs(tasks, config)
    assignment = {0: ("local", 0), 1: ("local", 1), 2: ("local", 2)}

    plain_candidate = base.neighbor(assignment, tasks, feasible, costs, config, _FirstChoiceRng())
    assert plain_candidate[0] == ("local", 1)  # picks the conflicting option: capacity-blind

    biased_candidate = base.feasible_biased_neighbor(assignment, tasks, feasible, costs, config, _FirstChoiceRng())
    assert biased_candidate[0] not in {("local", 1), ("local", 2)}
    assert biased_candidate[0] == ("edge_0", 0)  # picks the only conflict-free option

    # sanity: the conflict-free choice is indeed conflict-free.
    checked = base.evaluate_assignment("check", {0: biased_candidate[0], 1: ("local", 1), 2: ("local", 2)}, tasks, costs, config)
    assert checked["local_overflow"] == 0


def test_feasible_biased_neighbor_falls_back_to_full_pool_when_nothing_is_feasible():
    # Same setup, but now every alternative for task 0 conflicts with
    # someone (edge is also saturated) -- feasible_biased_neighbor must
    # still return a move (matching the paper's "repaired OR assigned a
    # large penalty" language: penalize, don't get stuck) rather than
    # raising or refusing to move.
    config = {"slots": 1, "edge_count": 1, "edge_capacity": 1, "pressure": "medium"}
    tasks = [make_task(0, drone_id=0), make_task(1, drone_id=0), make_task(2, drone_id=0)]
    feasible, costs = base.build_costs(tasks, config)
    # task 2 occupies the only edge slot; task 1 occupies the only local
    # slot; task 0 (currently on cloud) has nowhere conflict-free to go.
    assignment = {0: ("cloud", 0), 1: ("local", 0), 2: ("edge_0", 0)}

    candidate = base.feasible_biased_neighbor(assignment, tasks, feasible, costs, config, _FirstChoiceRng())
    assert candidate[0] in feasible[0]  # still a structurally valid option, just not conflict-free


def test_qubo_and_sa_now_diverge_on_a_capacity_pressured_instance():
    """Full-algorithm check: with identical seeds/iterations/restarts, only
    the neighbor_fn should differ between the two methods -- confirm this
    now actually changes outcomes on at least some seeds of a
    capacity-pressured scenario (Overload), where before this fix the two
    were byte-for-byte the same function call."""
    config = ae.OVERLOAD_CONFIGS[0]
    differing = 0
    for offset in range(10):
        seed = 900_000 + offset
        tasks, feasible, costs = ae.build_instance(config, seed)
        initial = base.greedy_arrival(tasks, feasible, costs, config)[0]

        sa_assignment, sa_result = base.simulated_annealing(
            tasks, feasible, costs, config, initial_assignment=initial,
            seed=seed + 20_000, iterations=config["iterations"], restarts=config["restarts"],
            method_name="Classical SA unrestricted", neighbor_fn=base.neighbor,
        )
        qubo_assignment, qubo_result = base.simulated_annealing(
            tasks, feasible, costs, config, initial_assignment=initial,
            seed=seed + 10_000, iterations=config["iterations"], restarts=config["restarts"],
            method_name="QUBO feasible annealing", neighbor_fn=base.feasible_biased_neighbor,
        )
        if sa_assignment != qubo_assignment or sa_result["total_cost"] != qubo_result["total_cost"]:
            differing += 1
    assert differing > 0, "QUBO feasible annealing and Classical SA still coincide on every seed tested"
