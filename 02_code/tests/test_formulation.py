"""The capacity constraints as printed in the article, evaluated literally on x_ijk, against the reservations of the code.

`printed` below is written from the text: edge load of slot k = sum over k' with k'+u <= k <= k'+p-1; uplink load of an
access point = sum over every edge or cloud option that is reached through it with k' <= k <= k'+u-1.  Expected values of
the examples were worked out by hand.
"""
import numpy as np
import pytest

from uavsched import legacy_bridge as lb
from uavsched import physical as ph
from uavsched import solvers as sv
from uavsched.instance import CLOUD, EDGE, LOCAL, cell_loads, evaluate

REFS = {"latency_s": 1.0, "energy_j": 1.0, "server_j": 1.0, "comm_s": 1.0, "late_s": 1.0}


def system(edges, slots=8, uplink=1, cloud_aps=(0,)):
    """One-second slots; an onboard processor so slow that nothing finishes there in one slot."""
    return ph.System(dt=1.0, slots=slots, local=ph.Server(5e8, 1, 1e-27), edges=edges, cloud_speed=1e9, backhaul_bps=1e12, backhaul_delay=0.0,
                     tx_power=0.2, uplink_units=uplink, unit_fraction=1.0, cloud_aps=cloud_aps, refs=REFS)


def task(drone, bits=1e6, deadline=8):
    return ph.PhysicalTask(drone, 0, deadline, 1.0, False, bits=bits, cycles=1e9)


def pick(inst, i, kind, dest, start):
    return next(o for o in inst.options_of(i) if (inst.kind[o], inst.dest[o], inst.slot[o]) == (kind, dest, start))


def printed(inst, s, assignment):
    """{(family, resource, slot): load} from the printed sums; durations in slots."""
    load = {}
    for o in assignment:
        k, p = int(inst.slot[o]), int(inst.completion[o] - inst.slot[o])
        u = round(float(inst.components["upload_s"][o]) / s.dt)
        d = int(inst.dest[o]) - 1
        if inst.kind[o] == EDGE:
            for t in range(k + u, k + p):
                load["edge", d, t] = load.get(("edge", d, t), 0) + 1
        if inst.kind[o] != LOCAL:
            ap = s.edges[d].ap if inst.kind[o] == EDGE else s.cloud_aps[d - len(s.edges)]
            for t in range(k, k + u):
                load["uplink", ap, t] = load.get(("uplink", ap, t), 0) + 1
    return load


def reserved(inst, assignment):
    return {tuple(inst.cell_label[c]): int(v) for c, v in enumerate(cell_loads(inst, np.asarray(assignment))) if v and inst.cell_label[c][0] != "local"}


ONE = (ph.Server(1e9, 1, 1e-28),)


def test_uploads_and_processing_overlap_like_a_pipeline():
    s = system(ONE)
    inst = ph.build("t", s, [task(0), task(1)], np.full((2, 1, 8), 1e6))
    a = [pick(inst, 0, EDGE, 1, 0), pick(inst, 1, EDGE, 1, 1)]
    assert printed(inst, s, a) == reserved(inst, a) == {("uplink", 0, 0): 1, ("uplink", 0, 1): 1, ("edge", 0, 1): 1, ("edge", 0, 2): 1}
    assert evaluate(inst, np.array(a))["feasible"]


def test_real_collisions_are_still_found():
    s = system(ONE)
    rate = np.full((2, 1, 8), 1e6)
    inst = ph.build("t", s, [task(0), task(1)], rate)
    e = evaluate(inst, np.array([pick(inst, 0, EDGE, 1, 0), pick(inst, 1, EDGE, 1, 0)]))
    assert (e["overflow_uplink"], e["overflow_edge"]) == (1, 1)
    # uploads of 2 slots (0-1) and 1 slot (1) on an uplink with two units end together: only the processor is overloaded
    wide = ph.build("t", system(ONE, uplink=2), [task(0, bits=2e6), task(1)], rate)
    e = evaluate(wide, np.array([pick(wide, 0, EDGE, 1, 0), pick(wide, 1, EDGE, 1, 1)]))
    assert (e["overflow_uplink"], e["overflow_edge"]) == (0, 1)


def test_destinations_behind_one_access_point_share_it():
    two = (ph.Server(1e9, 1, 1e-28, ap=0), ph.Server(1e9, 1, 1e-28, ap=0))
    s = system(two, uplink=2)
    inst = ph.build("t", s, [task(d) for d in range(3)], np.full((3, 1, 8), 1e6))
    a = [pick(inst, 0, EDGE, 1, 0), pick(inst, 1, EDGE, 2, 0), pick(inst, 2, CLOUD, 3, 0)]
    assert printed(inst, s, a) == reserved(inst, a) == {("uplink", 0, 0): 3, ("edge", 0, 1): 1, ("edge", 1, 1): 1}
    assert evaluate(inst, np.array(a))["overflow_uplink"] == 1


def test_access_points_are_separate_resources_and_the_cloud_has_a_route():
    two = (ph.Server(1e9, 1, 1e-28, ap=0), ph.Server(1e9, 1, 1e-28, ap=1))
    s = system(two, cloud_aps=(0, 1))
    inst = ph.build("t", s, [task(d) for d in range(3)], np.full((3, 2, 8), 1e6))
    free = [pick(inst, 0, EDGE, 1, 0), pick(inst, 1, EDGE, 2, 0)]
    assert evaluate(inst, np.array([*free, pick(inst, 2, CLOUD, 3, 1)]))["feasible"]
    for route, dest in ((0, 3), (1, 4)):
        a = [*free, pick(inst, 2, CLOUD, dest, 0)]
        assert printed(inst, s, a) == reserved(inst, a)
        assert reserved(inst, a)["uplink", route, 0] == 2 and evaluate(inst, np.array(a))["overflow_uplink"] == 1


def test_upload_across_an_outage():
    rate = np.full((1, 1, 8), 1e6)
    rate[0, 0, 1:3] = 0.0
    s = system(ONE)
    inst = ph.build("t", s, [task(0, bits=2e6, deadline=4)], rate)
    o = pick(inst, 0, EDGE, 1, 0)
    assert printed(inst, s, [o]) == reserved(inst, [o]) == {**{("uplink", 0, t): 1 for t in range(4)}, ("edge", 0, 4): 1}
    assert inst.completion[o] == 5 and inst.components["late_s"][o] == 1.0
    assert inst.components["tx_j"][o] == pytest.approx(0.2 * 2) and inst.components["comm_s"][o] == pytest.approx(4)
    assert evaluate(inst, np.array([o]))["feasible"], "a late task costs more and is not infeasible"


@pytest.mark.parametrize("name", ["small_medium", "het_small", "overload_small"])
def test_without_uploads_the_first_formulation_is_recovered(name):
    """u = 0: every edge option of the normalized scenarios holds the server from its start slot for its whole duration."""
    config = lb.find_config(name)
    inst = lb.make(config, config["seed_start"])
    edge = np.flatnonzero(inst.kind == EDGE)
    assert len(edge)
    for o in edge:
        cells = [inst.cell_label[c] for c in inst.load_cell[inst.load_ptr[o]:inst.load_ptr[o + 1]]]
        assert {c[2] for c in cells} == set(range(inst.slot[o], inst.completion[o])) and {c[0] for c in cells} == {"edge"}


def test_random_schedules_give_the_printed_loads():
    rng = np.random.default_rng(11)
    servers = (ph.Server(1e9, 2, 1e-28, ap=0), ph.Server(2e9, 1, 1e-28, ap=1), ph.Server(5e8, 1, 1e-28, ap=0))
    s = system(servers, slots=14, uplink=2, cloud_aps=(0, 1))
    rate = rng.uniform(2e5, 2e6, (4, 2, 14)) * (rng.random((4, 2, 14)) > 0.2)
    inst = ph.build("t", s, [task(int(d), bits=float(rng.uniform(5e5, 2e6)), deadline=9) for d in rng.integers(0, 4, 8)], rate)
    for _ in range(200):
        a = np.array([rng.integers(p, q) for p, q in zip(inst.opt_ptr[:-1], inst.opt_ptr[1:])])
        assert printed(inst, s, a) == reserved(inst, a)
    best = sv.exact_milp(inst, 30.0)
    if best["status"] == "optimal":
        load = printed(inst, s, best["assignment"])
        assert all(v <= (2 if f == "uplink" else servers[r].units) for (f, r, _), v in load.items())
