"""The compact conflict QUBO must be genuinely derived from a real, solved
scenario instance -- not synthesized -- and a compact solution, once
decoded, must correspond to an actual, correctly-scored change in the
original problem.
"""

from __future__ import annotations

import itertools
import math

import compact_conflict_qubo as cqb
import run_article_extended_experiments as base


def test_conflict_pairs_are_found_in_real_adversarial_instances():
    config = base.CONFIGS[2]  # small_high: enough critical tasks to produce conflicts
    total_pairs = 0
    for offset in range(10):
        seed = 50_000 + 2 * 10_000 + offset
        tasks = base.generate_instance(config, seed)
        feasible, costs = base.build_costs(tasks, config)
        myopic, _ = base.greedy_arrival(tasks, feasible, costs, config)
        pairs = cqb.extract_conflict_pairs(tasks, feasible, costs, myopic, max_pairs=6, config=config)
        total_pairs += len(pairs)
    assert total_pairs > 0, "expected the adversarial generator to produce at least some real conflicts"


def test_conflict_pairs_never_share_a_task():
    config = base.CONFIGS[4]  # larger_high
    for offset in range(10):
        seed = 50_000 + 4 * 10_000 + offset
        tasks = base.generate_instance(config, seed)
        feasible, costs = base.build_costs(tasks, config)
        myopic, _ = base.greedy_arrival(tasks, feasible, costs, config)
        pairs = cqb.extract_conflict_pairs(tasks, feasible, costs, myopic, max_pairs=10, config=config)
        seen: set[int] = set()
        for pair in pairs:
            assert pair.critical_id not in seen
            assert pair.low_id not in seen
            seen.add(pair.critical_id)
            seen.add(pair.low_id)


def test_conflict_pairs_require_positive_critical_gain():
    """Every extracted ConflictPair must represent a real conflict -- the
    critical task actually benefits (critical_gain > 0) from taking the
    contested edge slot. extract_conflict_pairs must not create a pair
    when the critical task's current placement is already cheaper than
    its best edge option (e.g. edge/slot mismatch penalties outweighing
    the benefit of being on an edge at all)."""
    checked = 0
    for config in base.CONFIGS:
        for offset in range(30):
            seed = 50_000 + base.CONFIGS.index(config) * 10_000 + offset
            tasks = base.generate_instance(config, seed)
            feasible, costs = base.build_costs(tasks, config)
            myopic, _ = base.greedy_arrival(tasks, feasible, costs, config)
            pairs = cqb.extract_conflict_pairs(tasks, feasible, costs, myopic, max_pairs=6, config=config)
            for pair in pairs:
                assert pair.critical_gain > 0, f"{config['name']} seed={seed}: non-beneficial pair was not filtered"
                checked += 1
    assert checked > 0, "expected at least some extracted pairs across the sweep to validate the invariant on"


def test_shared_cell_pairs_stay_within_the_myopic_capacity_when_each_pair_avoids_its_own_forbidden_corner():
    """Two pairs CAN share an (edge_id, slot) capacity cell when
    edge_capacity > 1 -- e.g. larger_high seed=90000 has two different
    critical tasks whose individually-cheapest edge option is the same
    slot, occupied (at capacity=2) by two different low-priority tasks;
    extract_conflict_pairs correctly produces two independent pairs for
    that one shared cell (both are still genuine, critical_gain>0
    conflicts). This test verifies the claim that actually matters
    for the no-coupling decision: whenever two pairs sharing a cell each
    stay in one of their own non-m_conf-forbidden corners (i.e. neither is
    the "critical moves in while low stays" corner m_conf already penalizes
    independently, per pair), the combined effect never pushes THAT
    SPECIFIC shared cell's real occupancy above the myopic baseline -- so no
    additional cross-pair coupling term is needed to keep it capacity-safe.
    Measured directly at the shared cell, not via the global edge_overflow
    field: a pair's low_next_best destination can independently land in a
    different, already-busy cell elsewhere and raise the GLOBAL overflow --
    a pre-existing, already-disclosed surrogate-model limitation (point 6 of
    this module's docstring) unrelated to the cross-pair coupling question
    this test isolates, and not something either the old or the corrected
    coupling term ever modeled anyway."""

    def cell_occupancy(decoded, edge_id, slot) -> int:
        count = 0
        for task_id, (destination, opt_slot) in decoded.items():
            if destination != f"edge_{edge_id}":
                continue
            duration = int(costs[(task_id, destination, opt_slot)].get("duration", 1))
            if opt_slot <= slot < opt_slot + duration:
                count += 1
        return count

    checked_shared_cells = 0
    for config in base.CONFIGS:
        for offset in range(30):
            seed = 50_000 + base.CONFIGS.index(config) * 10_000 + offset
            tasks = base.generate_instance(config, seed)
            feasible, costs = base.build_costs(tasks, config)
            myopic, _ = base.greedy_arrival(tasks, feasible, costs, config)
            pairs = cqb.extract_conflict_pairs(tasks, feasible, costs, myopic, max_pairs=10, config=config)
            by_cell: dict[tuple[str, int], list[int]] = {}
            for idx, pair in enumerate(pairs):
                by_cell.setdefault(pair.edge_slot, []).append(idx)
            sharing_groups = [(cell, idxs) for cell, idxs in by_cell.items() if len(idxs) >= 2]
            if not sharing_groups:
                continue
            qubo = cqb.build_compact_qubo_from_instance(tasks, feasible, costs, myopic, max_pairs=10, name="chk", config=config)
            for (edge_name, slot), group in sharing_groups:
                edge_id = int(edge_name.split("_")[1])
                myopic_occ = cell_occupancy(myopic, edge_id, slot)
                # only the first two pairs of the group, to keep the corner enumeration small
                p0, p1 = group[0], group[1]
                for c0, c1 in itertools.product([(0, 0), (1, 0), (1, 1)], repeat=2):
                    bits = [0] * qubo.qubits
                    bits[2 * p0], bits[2 * p0 + 1] = c0
                    bits[2 * p1], bits[2 * p1 + 1] = c1
                    decoded = cqb.decode_to_assignment(qubo, tuple(bits), myopic)
                    occ = cell_occupancy(decoded, edge_id, slot)
                    assert occ <= myopic_occ, (
                        f"{config['name']} seed={seed}: shared cell {edge_name}/{slot}, pairs {p0}/{p1} "
                        f"corners {c0}/{c1} raised occupancy to {occ} (myopic {myopic_occ}) without either "
                        f"pair using its own m_conf-forbidden corner"
                    )
                checked_shared_cells += 1
    assert checked_shared_cells > 0, "expected at least one shared-cell case across the sweep (seen in larger_high seed=90000)"


def test_no_cross_pair_coupling_in_the_compact_qubo():
    """The compact QUBO's quadratic dict must only ever contain each
    pair's own (low_bit, crit_bit) term -- no quadratic term should link
    bits belonging to two different pairs."""
    checked = 0
    for config in base.CONFIGS:
        for offset in range(10):
            seed = 50_000 + base.CONFIGS.index(config) * 10_000 + offset
            tasks = base.generate_instance(config, seed)
            feasible, costs = base.build_costs(tasks, config)
            myopic, _ = base.greedy_arrival(tasks, feasible, costs, config)
            qubo = cqb.build_compact_qubo_from_instance(tasks, feasible, costs, myopic, max_pairs=6, name="chk", config=config)
            if qubo.qubits < 4:
                continue  # need >=2 pairs for a cross-pair term to even be possible
            for (i, j) in qubo.quadratic:
                assert i // 2 == j // 2, f"{config['name']} seed={seed}: cross-pair coupling found at ({i},{j})"
            checked += 1
    assert checked > 0, "expected at least some multi-pair instances across the sweep"


def test_decoded_assignment_is_syntactically_complete_and_individually_feasible():
    """Every decoded bitstring must remain a SYNTACTICALLY VALID full
    assignment -- exactly one (destination, slot) per task, every option
    drawn from that task's own feasible set -- regardless of whether the
    resulting assignment is capacity-feasible. Capacity feasibility is a
    separate question, checked by
    test_low_next_best_capacity_feasibility_is_tracked_and_mostly_true
    below and by test_m_conf_forbids_the_capacity_violating_corner."""
    checked = 0
    for config in base.CONFIGS:
        for offset in range(15):
            seed = 50_000 + base.CONFIGS.index(config) * 10_000 + offset
            tasks = base.generate_instance(config, seed)
            feasible, costs = base.build_costs(tasks, config)
            myopic, _ = base.greedy_arrival(tasks, feasible, costs, config)
            qubo = cqb.build_compact_qubo_from_instance(tasks, feasible, costs, myopic, max_pairs=6, name="chk", config=config)
            if qubo.qubits == 0:
                continue
            task_ids = {t.id for t in tasks}
            for bits in itertools.product((0, 1), repeat=qubo.qubits):
                decoded = cqb.decode_to_assignment(qubo, bits, myopic)
                assert set(decoded.keys()) == task_ids, f"{config['name']} seed={seed}: decoded assignment is missing or adds tasks"
                for task_id, option in decoded.items():
                    assert option in feasible[task_id], (
                        f"{config['name']} seed={seed}: task {task_id} decoded to {option}, not in its own feasible set"
                    )
                checked += 1
            break  # one full bitstring sweep per config is enough; this is exponential in qubits
    assert checked > 0


def test_low_next_best_capacity_feasibility_is_tracked_and_mostly_true():
    """low_next_best is chosen to be capacity-feasible against the myopic
    baseline (via _select_low_next_best), not merely individually feasible
    for the occupant alone -- and this is measured and exposed
    (low_next_best_capacity_feasible), not asserted blindly. The fallback
    (individually-feasible-only) path should be rare in the main scenarios,
    since occupants typically have some capacity-feasible alternative, but
    is not asserted to be zero -- forcing it to always succeed would test
    an artificially strengthened claim rather than real behavior; instead
    this test just confirms the flag is real (both True and False values
    are reachable in principle) and mostly True."""
    true_count = 0
    total = 0
    for config in base.CONFIGS:
        for offset in range(30):
            seed = 50_000 + base.CONFIGS.index(config) * 10_000 + offset
            tasks = base.generate_instance(config, seed)
            feasible, costs = base.build_costs(tasks, config)
            myopic, _ = base.greedy_arrival(tasks, feasible, costs, config)
            pairs = cqb.extract_conflict_pairs(tasks, feasible, costs, myopic, max_pairs=10, config=config)
            for pair in pairs:
                total += 1
                if pair.low_next_best_capacity_feasible:
                    true_count += 1
                # whichever branch was taken, low_next_best must still be a real,
                # individually-feasible option for the occupant
                assert pair.low_next_best in feasible[pair.low_id]
    assert total > 0
    assert true_count / total >= 0.8, (
        f"only {true_count}/{total} low_next_best choices were capacity-feasible against the myopic baseline "
        "-- if this drops much further, the capacity-aware selection may not be finding feasible alternatives "
        "when they exist"
    )


def test_compact_qubo_coefficients_are_not_random_and_reflect_real_costs():
    config = base.CONFIGS[2]
    seed = 50_000 + 2 * 10_000
    tasks = base.generate_instance(config, seed)
    feasible, costs = base.build_costs(tasks, config)
    myopic, _ = base.greedy_arrival(tasks, feasible, costs, config)
    qubo_a = cqb.build_compact_qubo_from_instance(tasks, feasible, costs, myopic, max_pairs=6, name="a", config=config)
    qubo_b = cqb.build_compact_qubo_from_instance(tasks, feasible, costs, myopic, max_pairs=6, name="b", config=config)
    # determinism: same real instance -> identical coefficients (no RNG anywhere in the construction).
    assert qubo_a.linear.tolist() == qubo_b.linear.tolist()
    assert qubo_a.quadratic == qubo_b.quadratic
    if qubo_a.qubits:
        # the "low" bit's linear coefficient is a real cost difference read from `costs`,
        # not a value drawn from any fixed synthetic range.
        pair0 = qubo_a.pairs[0]
        expected_h0 = (
            costs[(pair0.low_id, *pair0.low_next_best)]["objective"]
            - costs[(pair0.low_id, *pair0.low_current_option)]["objective"]
        )
        assert math.isclose(qubo_a.linear[0], expected_h0, rel_tol=1e-9)


def test_compact_qubo_optimum_decodes_to_the_predicted_real_cost_delta():
    """The strongest check: brute-force the
    compact QUBO's own optimum (no outside help), decode it into a real
    assignment change, and confirm evaluate_assignment's actual cost delta
    matches the compact energy exactly, whenever the decoded solution
    doesn't hit some other, unrelated capacity conflict the compact model
    was never told about."""
    checked = 0
    for config in base.CONFIGS:
        for offset in range(30):
            seed = 50_000 + base.CONFIGS.index(config) * 10_000 + offset
            tasks = base.generate_instance(config, seed)
            feasible, costs = base.build_costs(tasks, config)
            myopic, myopic_result = base.greedy_arrival(tasks, feasible, costs, config)
            qubo = cqb.build_compact_qubo_from_instance(tasks, feasible, costs, myopic, max_pairs=6, name="chk", config=config)
            if qubo.qubits == 0:
                continue
            all_costs = cqb.all_costs(qubo)
            best_bits, best_energy = min(all_costs.items(), key=lambda kv: kv[1])
            decoded = cqb.decode_to_assignment(qubo, best_bits, myopic)
            real_result = base.evaluate_assignment("decoded", decoded, tasks, costs, config)
            real_delta = real_result["total_cost"] - myopic_result["total_cost"]
            same_overflow = (
                real_result["local_overflow"] == myopic_result["local_overflow"]
                and real_result["edge_overflow"] == myopic_result["edge_overflow"]
            )
            if same_overflow:
                assert math.isclose(real_delta, best_energy, rel_tol=0, abs_tol=1e-6), (
                    f"{config['name']} seed={seed}: compact energy {best_energy} != real delta {real_delta}"
                )
                checked += 1
    # Not every instance yields a usable check: some have no extracted
    # conflict pairs, others hit an unrelated capacity conflict elsewhere
    # in the instance that the compact model was never told about (hence
    # the same_overflow guard above). Measured directly: 202/205 attempted
    # (7 configs x 30 seeds) pass the same_overflow guard, since
    # low_next_best prefers capacity-feasible alternatives. 150 is a floor
    # well below the observed 202 that still catches a regression toward a
    # much weaker rate.
    assert checked >= 150, f"too few validated instances: {checked}"


def test_m_conf_forbids_the_capacity_violating_corner():
    """Forcing the (low stays, critical moves in) corner for a pair must
    correspond to a genuine capacity violation when decoded for real --
    proving the compact model's "infeasible" corner is not an arbitrary
    penalty but tracks a real constraint."""
    config = base.CONFIGS[2]
    found_case = False
    for offset in range(15):
        seed = 50_000 + 2 * 10_000 + offset
        tasks = base.generate_instance(config, seed)
        feasible, costs = base.build_costs(tasks, config)
        myopic, myopic_result = base.greedy_arrival(tasks, feasible, costs, config)
        qubo = cqb.build_compact_qubo_from_instance(tasks, feasible, costs, myopic, max_pairs=6, name="chk", config=config)
        if qubo.qubits == 0:
            continue
        bits = [0] * qubo.qubits
        bits[1] = 1  # critical bit of pair 0: move critical in, low stays -> should be infeasible
        decoded = cqb.decode_to_assignment(qubo, tuple(bits), myopic)
        real_result = base.evaluate_assignment("forced", decoded, tasks, costs, config)
        if real_result["edge_overflow"] > myopic_result["edge_overflow"]:
            found_case = True
            break
    assert found_case, "expected at least one seed where forcing the (0,1) corner creates a real capacity violation"
