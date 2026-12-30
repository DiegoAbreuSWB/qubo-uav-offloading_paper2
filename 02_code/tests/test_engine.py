"""Properties that every battery relies on.  Each test takes a few seconds.

Run with: python -m pytest -q tests
"""

import random

import numpy as np
import pytest

from batteries import e00_qubo, phys
from batteries import e04_components as e04
from uavsched import kernel
from uavsched import legacy_bridge as lb
from uavsched import oracle, qubo
from uavsched import physical as ph
from uavsched import solvers as sv
from uavsched import workloads as wl
from uavsched.instance import BASE_PENALTY, CLOUD, EDGE, LOCAL, evaluate
from uavsched.pyrand import next_float, randbelow, seed_state


def micro_system(**change):
    spec = dict(dt=0.5, slots=12, local=ph.Server(1e9, 1, 1e-27), edges=(ph.Server(5e9, 1, 1e-28),), cloud_speed=2e10, backhaul_bps=2e7, backhaul_delay=0.2,
                tx_power=0.2, uplink_units=1, unit_fraction=1.0, refs={"latency_s": 2.0, "energy_j": 3.0, "server_j": 15.0, "comm_s": 1.0, "late_s": 0.5})
    return ph.System(**{**spec, **change})


def test_random_stream_is_the_one_of_cpython():
    for seed in (0, 50_000, 2_010_017):
        ours, theirs = seed_state(seed), random.Random(seed)
        for n in (2, 7, 63, 64, 65, 1000):
            assert randbelow(ours, n) == theirs.randrange(n)
            assert next_float(ours) == theirs.random()


@pytest.mark.parametrize("name", ["tiny_exact", "small_high", "het_small", "mixed_small"])
def test_exact_solvers_agree_and_bound_the_heuristics(name):
    config = lb.find_config(name)
    for k in range(3):
        inst = lb.make(config, config["seed_start"] + k)
        milp, bnb = sv.exact_milp(inst, 30.0), sv.exact_bnb(inst)
        assert milp["status"] == bnb["status"] == "optimal"
        assert milp["cost"] == pytest.approx(bnb["cost"], abs=1e-6)
        assert evaluate(inst, milp["assignment"])["feasible"]
        for m, row in sv.solve_all(inst, k, 300).items():
            if row["feasible"]:
                assert row["cost"] >= milp["cost"] - 1e-6, m


@pytest.mark.parametrize("policy", ["SA", "QFA"])
def test_annealer_reports_the_energy_of_the_schedule_it_returns(policy):
    config = lb.find_config("overload_small")
    inst = lb.make(config, config["seed_start"])
    init = sv.run_greedy(inst, "Arrival")
    for full in (True, False):
        a, energy, stats = sv.run_anneal(inst, init, BASE_PENALTY, 5, 400, 2, policy, full_eval=full)
        assert energy == pytest.approx(evaluate(inst, a, BASE_PENALTY)["energy"], abs=1e-6)
        assert energy <= evaluate(inst, init, BASE_PENALTY)["energy"] + 1e-9
    if policy == "QFA":  # an infeasible proposal is made only when no feasible move exists
        assert stats["infeasible_proposals"] <= stats["fallbacks"]


@pytest.mark.parametrize("family", ["unit", "multislot", "uplink"])
def test_qubo_ground_state_is_the_optimal_schedule(family):
    drawn = [e00_qubo.generate(family, seed)[0] for seed in range(20)]
    inst = min((i for i in drawn if sv.exact_milp(i, 30.0)["status"] == "optimal"), key=lambda i: qubo.build(i, 1.0, np.ones(3)).n)
    exact = sv.exact_milp(inst, 30.0)
    weight = 2.0 * (1.0 + sum(inst.obj[a:b].max() for a, b in zip(inst.opt_ptr[:-1], inst.opt_ptr[1:])))
    model = qubo.build(inst, weight, np.full(3, weight))
    energy, states = qubo.brute_force(model, limit=24)
    assert energy == pytest.approx(exact["cost"], abs=1e-6)
    for state in states:
        a = qubo.decode(inst, model, state)
        assert a is not None and evaluate(inst, a)["feasible"]


def test_upload_length_follows_the_link():
    rate = np.full((1, 1, 12), 8e6)            # 4 Mbit per slot of 0.5 s
    rate[0, 0, 3:5] = 0.0                       # the link is down in slots 3 and 4
    task = ph.PhysicalTask(0, 0, 12, 1.0, False, bits=8e6, cycles=2.5e9)
    inst = ph.build("t", micro_system(), [task], rate)
    edge = {int(inst.slot[o]): o for o in range(inst.n_options) if inst.kind[o] == EDGE}
    upload = {k: inst.components["upload_s"][o] / 0.5 for k, o in edge.items()}
    assert (upload[0], upload[2], upload[3], upload[5]) == (2, 4, 4, 2)
    assert inst.completion[edge[2]] == 2 + 4 + 1                                                    # upload, then one slot of processing
    held = {inst.cell_label[c][0::2] for c in inst.load_cell[inst.load_ptr[edge[2]]:inst.load_ptr[edge[2] + 1]]}
    assert held == {("uplink", 2), ("uplink", 3), ("uplink", 4), ("uplink", 5), ("edge", 6)}
    assert inst.components["comm_s"][edge[2]] == pytest.approx(4 * 0.5)                             # the channel stays reserved while the link is down
    assert inst.components["tx_j"][edge[2]] == pytest.approx(0.2 * 2 * 0.5)                         # but the radio transmits only in slots 2 and 5


def test_uplink_limit_makes_a_compute_feasible_schedule_infeasible():
    rate = np.full((3, 1, 12), 8e6)
    tasks = [ph.PhysicalTask(d, 0, 12, 1.0, False, bits=8e6, cycles=2.5e9) for d in range(3)]
    server = (ph.Server(5e9, 3, 1e-28),)
    verdict = {}
    for units in (1, 3):
        inst = ph.build("t", micro_system(uplink_units=units, edges=server), tasks, rate)
        together = np.array([next(o for o in inst.options_of(i) if inst.kind[o] == EDGE and inst.slot[o] == 0) for i in range(3)])
        verdict[units] = evaluate(inst, together)
    assert verdict[1]["overflow_edge"] == verdict[3]["overflow_edge"] == 0
    assert (verdict[1]["feasible"], verdict[1]["overflow_uplink"]) == (False, 4)
    assert verdict[3]["feasible"]


def test_physical_optimum_matches_the_slot_by_slot_oracle():
    rng = np.random.default_rng(3)
    for _ in range(3):
        rate = rng.uniform(4e6, 2e7, (2, 1, 12))
        tasks = [ph.PhysicalTask(int(rng.integers(2)), int(rng.integers(3)), int(rng.integers(5, 12)), float(rng.integers(1, 9)), bool(rng.integers(2)), float(rng.uniform(4e6, 1.2e7)), float(rng.uniform(5e8, 2e9))) for _ in range(3)]
        system = micro_system()
        inst = ph.build("t", system, tasks, rate)
        assert sv.exact_milp(inst, 30.0)["cost"] == pytest.approx(oracle.enumerate_optimum(system, tasks, rate)[0], rel=1e-9)


def test_local_energy_follows_the_speed_of_one_core():
    assert ph.Server(4e9, 1, 1e-27, cores=4).joules(1e9) == pytest.approx(1.0)
    assert ph.Server(1e9, 1, 1e-27).joules(1e9) == pytest.approx(1.0)
    assert LOCAL != EDGE


def test_workload_controls():
    """Moving and hovering UAVs start at the same places; ties in arrival order do not favour ordinary tasks."""
    fly = lambda speed: wl.waypoint_hover(3, 6, 40, 0.25, 2000.0, 100.0, speed, (2.0, 6.0))[0]
    moving, still = fly((10.0, 30.0)), fly((0.0, 0.0))
    assert np.abs(moving[:, 0, :2] - still[:, 0, :2]).max() <= 30.0 * 0.125 + 1e-9
    assert np.ptp(still, axis=1).max() == 0
    spec = dict(tasks=48, critical=16, uavs=6, size_mb=[5, 15], cycles_per_bit=[200, 300], ordinary_window=[0, 24], burst_start=[16, 24], bursts=1, burst_slots=4,
                order="uncorrelated", slack=dict(critical=2.0, ordinary=4.0))
    first, ties = 0, 0
    for seed in range(60):
        tasks = wl.make_tasks(seed, spec, 0.5, dict(upload_bps=5e7, edge_hz=2e10))
        for i, a in enumerate(tasks):
            for b in tasks[i + 1:]:
                if a.release == b.release and a.critical != b.critical:
                    ties += 1
                    first += a.critical
    assert ties > 500 and 0.4 < first / ties < 0.6


def test_backhaul_is_latency_not_radio_time():
    system = micro_system()
    task = ph.PhysicalTask(0, 0, 8, 1.0, False, 8e6, 1e9)
    rate = np.full((1, 1, system.slots), 2e7)
    inst = ph.build("one", system, [task], rate)
    edge, cloud = (np.flatnonzero((inst.kind == k) & (inst.slot == 0))[0] for k in (EDGE, CLOUD))
    c = inst.components
    assert c["comm_s"][cloud] == c["comm_s"][edge] == 0.5 and c["backhaul_s"][cloud] == 0.4 and c["backhaul_s"][edge] == 0
    assert c["latency_s"][cloud] == 0.5 + 1.0  # upload, then backhaul 0.4 + delay 0.2 + processing 0.05 in two slots


def _fixed_state(seed):
    """An instance with a loaded state, to compare the two ways of drawing the biased proposal."""
    condition = next(c for c in e04.CFG["conditions"] if c["name"] == "uplink1-adv")
    inst, _ = phys.los_instance(e04.CFG, condition, seed)
    state = np.asarray(sv.run_greedy(inst, "Priority"))
    load = np.zeros(len(inst.cap), dtype=np.int64)
    for o in state:
        for p in range(inst.load_ptr[o], inst.load_ptr[o + 1]):
            load[inst.load_cell[p]] += inst.load_amt[p]
    return inst, state, load


def test_both_draws_of_the_biased_proposal_have_the_same_law():
    """Listing the fitting options and drawing until one fits must both be uniform over the fitting options."""
    from scipy.stats import chi2_contingency

    p_values = []
    for seed in (700_200, 700_201):
        inst, state, load = _fixed_state(seed)
        pool = np.empty(int(np.diff(inst.opt_ptr).max()), dtype=np.int64)
        for i in range(0, inst.n_tasks, 3):
            lo, hi, old = inst.opt_ptr[i], inst.opt_ptr[i + 1], state[i]
            free = load.copy()
            for p in range(inst.load_ptr[old], inst.load_ptr[old + 1]):
                free[inst.load_cell[p]] -= inst.load_amt[p]
            fitting = [o for o in range(lo, hi) if o != old and kernel._fits(o, inst.load_ptr, inst.load_cell, inst.load_amt, inst.cap, free)]
            counts = []
            for draws in (kernel.SCAN, kernel.REJECTION):
                rng, seen = seed_state(1000 + i + draws), np.zeros(hi - lo, dtype=int)
                for _ in range(20_000):
                    o, _ = kernel._draw_fitting(rng, lo, hi - lo, old, inst.load_ptr, inst.load_cell, inst.load_amt, inst.cap, free, pool, draws)
                    if o >= 0:
                        seen[o - lo] += 1
                counts.append(seen)
            assert set(np.flatnonzero(counts[0]) + lo) == set(fitting) == set(np.flatnonzero(counts[1]) + lo)
            if len(fitting) > 1:
                p_values.append(chi2_contingency(np.array(counts)[:, np.array(fitting) - lo]).pvalue)
    assert len(p_values) >= 10 and min(p_values) > 0.05 / len(p_values)


def test_nothing_fits_falls_back_to_minus_one():
    inst, state, load = _fixed_state(700_200)
    full = inst.cap.astype(np.int64).copy()
    pool = np.empty(int(np.diff(inst.opt_ptr).max()), dtype=np.int64)
    for draws in (kernel.SCAN, kernel.REJECTION):
        o, seen = kernel._draw_fitting(seed_state(1), inst.opt_ptr[0], inst.opt_ptr[1] - inst.opt_ptr[0], state[0], inst.load_ptr, inst.load_cell, inst.load_amt, inst.cap, full, pool, draws)
        assert o == -1 and seen == draws + inst.opt_ptr[1] - inst.opt_ptr[0] - 1


def test_columns_left_out_by_the_upper_bound_do_not_change_the_optimum():
    for name in ("uplink1-adv", "uplink4-unc", "uplink2-adv"):
        condition = next(c for c in e04.CFG["conditions"] if c["name"] == name)
        for seed in (700_210, 700_211):
            inst, _ = phys.los_instance(e04.CFG, condition, seed)
            greedy = [evaluate(inst, sv.run_greedy(inst, r)) for r in sv.GREEDY]
            upper = min(g["cost"] for g in greedy if g["feasible"])
            whole, reduced = sv.exact_milp(inst, 60.0), sv.exact_milp(inst, 60.0, upper=upper)
            assert whole["status"] == reduced["status"] == "optimal"
            assert reduced["columns"] < whole["columns"]
            assert reduced["cost"] == pytest.approx(whole["cost"], rel=1e-9)
