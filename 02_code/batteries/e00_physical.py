"""E00c -- independent validation of the physical models on recuts of every new scenario.

Reference: ``uavsched.oracle``, a slot-by-slot re-implementation that shares no code
with the option builder, the evaluator, the kernels or the MILP.

For recuts of E04, E06, E06B, E07, E08 and E09 it checks that
1. both implementations offer exactly the same decisions with the same cost,
   completion and occupancy (all tasks of a full-size instance);
2. cost and capacity excess agree on random assignments, feasible or not;
3. enumeration, MILP and branch and bound give the same optimum on a recut of tasks
   that compete with each other.

``demo`` is the case required for R2.3: an assignment that is feasible for the
processors violates the uplink, and a control with enough uplink.

Usage: python -m batteries.e00_physical
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from batteries import phys
from uavsched import oracle
from uavsched import physical as ph
from uavsched import solvers as sv
from uavsched.instance import CLOUD, EDGE, LOCAL, RES_NAMES, cell_loads, evaluate
from uavsched.runner import CONFIGS, load_config, run_jobs

KIND = {LOCAL: "local", EDGE: "edge", CLOUD: "cloud"}
RECUT_TASKS = 6


def parts(battery: str, condition: dict, seed: int):
    if battery == "E07":
        from batteries import e07_flypaw as m
        return m.parts(condition, seed)
    if battery == "E08":
        from batteries import e08_ericsson as m
        return m.parts(condition, seed)
    if battery == "E09":
        from batteries import e09_google as m
        return m.parts(condition, seed)[:3]
    from batteries import phys
    return phys.los_parts(load_config(battery), condition, seed)[:3]


def key_of(inst, system, o: int):
    kind = KIND[int(inst.kind[o])]
    index = {"local": 0, "edge": int(inst.dest[o]) - 1, "cloud": int(inst.dest[o]) - 1 - len(system.edges)}[kind]
    return kind, index, int(inst.slot[o])


def occupancy(inst, o: int) -> dict:
    return {inst.cell_label[c]: int(a) for c, a in zip(inst.load_cell[inst.load_ptr[o]:inst.load_ptr[o + 1]], inst.load_amt[inst.load_ptr[o]:inst.load_ptr[o + 1]])}


def compare_options(inst, system, tasks, rate) -> dict:
    checked, worst, mismatches = 0, 0.0, 0
    for i, task in enumerate(tasks):
        reference = oracle.options(system, task, rate)
        own = {key_of(inst, system, o): o for o in inst.options_of(i)}
        mismatches += len(set(own) ^ set(reference))
        for key in set(own) & set(reference):
            o, r = own[key], reference[key]
            checked += 1
            worst = max(worst, abs(inst.obj[o] - r["cost"]) / max(1.0, abs(r["cost"])), abs(inst.components["uav_j"][o] - r["uav_j"]), abs(inst.components["edge_j"][o] - r["edge_j"]), abs(inst.components["late_s"][o] - r["late"]))
            mismatches += inst.completion[o] != r["end"] or occupancy(inst, o) != r["use"]
    return {"options_checked": checked, "option_mismatches": int(mismatches), "max_option_error": worst}


def compare_assignments(inst, system, tasks, rate, rng, count: int) -> dict:
    worst, mismatch, violated = 0.0, 0, 0
    for _ in range(count):
        a = np.array([rng.integers(p, q) for p, q in zip(inst.opt_ptr[:-1], inst.opt_ptr[1:])])
        ours = evaluate(inst, a)
        cost, excess = oracle.check(system, [oracle.simulate(system, t, rate, *key_of(inst, system, o)) for t, o in zip(tasks, a)])
        worst = max(worst, abs(cost - ours["cost"]) / max(1.0, cost))
        mismatch += any(excess[n] != ours[f"overflow_{n}"] for n in RES_NAMES)
        violated += not ours["feasible"]
    return {"assignments_checked": count, "assignments_violating": violated, "assignment_mismatches": mismatch, "max_assignment_error": worst}


def worker(job: dict) -> list[dict]:
    if job["battery"] == "demo":
        return demo()
    system, tasks, rate = parts(job["battery"], job["condition"], job["seed"])
    rng = np.random.default_rng([job["seed"], 99])
    inst = ph.build("full", system, tasks, rate)
    row = {"battery": job["battery"], "condition": job["condition"]["name"], "seed": job["seed"], "tasks": len(tasks),
           **compare_options(inst, system, tasks, rate), **compare_assignments(inst, system, tasks, rate, rng, 40)}
    # Recut: consecutive arrivals around a random task, which are the ones that compete.
    order = sorted(range(len(tasks)), key=lambda i: (tasks[i].release, i))
    first = int(rng.integers(0, len(tasks) - RECUT_TASKS + 1))
    cut = [tasks[i] for i in order[first:first + RECUT_TASKS]]
    small = ph.build("recut", system, cut, rate)
    reference, visited = oracle.enumerate_optimum(system, cut, rate)
    milp, bnb = phys.exact_optimum(small, 60.0), sv.exact_bnb(small)  # the path of the batteries, with the column reduction
    whole = sv.exact_milp(small, 60.0)
    ideal = sum(small.obj[a:b].min() for a, b in zip(small.opt_ptr[:-1], small.opt_ptr[1:]))
    row.update(recut_tasks=len(cut), recut_combinations=float(oracle.product_size(system, cut, rate)), enumeration_nodes=visited, enumeration=reference,
               milp=milp["cost"], milp_status=milp["status"], milp_columns=milp["columns"], milp_all_columns=whole["cost"], milp_all_columns_count=whole["columns"], bnb=bnb["cost"], bnb_status=bnb["status"], capacity_matters=bool(reference > ideal + 1e-6),
               optimum_agrees=bool((math.isinf(reference) and all(x["status"] == "infeasible" for x in (milp, whole, bnb))) or all(abs(x["cost"] - reference) < 1e-6 * max(1, reference) for x in (milp, whole, bnb))))
    return [row]


def demo() -> list[dict]:
    """Three simultaneous tasks of three UAVs, one server for three tasks, one or three uplink units."""
    rows = []
    for units in (1, 3):
        # Same constants as E04 (03_configs/E04.json); only the number of tasks, servers and uplink units is smaller.
        system = ph.System(dt=0.25, slots=16, local=ph.Server(1e9, 1, 1e-27), edges=(ph.Server(5e9, 3, 1e-27, cores=4),), cloud_speed=2e10, backhaul_bps=2e7, backhaul_delay=0.2,
                           tx_power=0.2, uplink_units=units, unit_fraction=0.25, refs={"latency_s": 1.7, "energy_j": 2.5, "server_j": 3.90625, "comm_s": 0.3, "late_s": 0.5})
        tasks = [ph.PhysicalTask(d, 0, 7, p, p > 2, 8e6, 2e9) for d, p in enumerate((1.0, 2.0, 9.0))]  # 1 MB, 250 cycles/bit, due at 1.75 s
        rate = np.full((3, 1, 16), 34e6)
        inst = ph.build("demo", system, tasks, rate)
        together = np.array([next(o for o in inst.options_of(i) if inst.kind[o] == EDGE and inst.slot[o] == 0) for i in range(3)])
        milp, bnb = sv.exact_milp(inst, 30), sv.exact_bnb(inst)
        full = oracle.full_product_optimum(system, tasks, rate)
        for name, a in (("all_offloaded_at_once", together), ("optimum", milp["assignment"])):
            e = evaluate(inst, a)
            load = cell_loads(inst, a)
            uplink = [int(load[c]) for c, l in enumerate(inst.cell_label) if l[0] == "uplink"]
            rows.append({"battery": "demo", "condition": f"uplink{units}", "schedule": name, "uplink_units": units, "cost": e["cost"], "feasible": e["feasible"],
                         **{f"overflow_{n}": e[f"overflow_{n}"] for n in RES_NAMES}, "uplink_load_by_slot": uplink, "uplink_busy_slots": int(np.count_nonzero(uplink)),
                         "decisions": [{"task": i, "destination": KIND[int(inst.kind[o])], "start_s": float(inst.slot[o] * 0.25), "completion_s": float(inst.completion[o] * 0.25), "deadline_s": 1.75, "critical": bool(inst.critical[i])} for i, o in enumerate(a)],
                         "enumerated_optimum": full, "milp": milp["cost"], "bnb": bnb["cost"], "optimum_agrees": bool(abs(full - milp["cost"]) < 1e-6 and abs(full - bnb["cost"]) < 1e-6)})
    return rows


def build_jobs() -> list[dict]:
    jobs = [{"job": "demo", "battery": "demo"}]
    for battery, per_condition in (("E04", 3), ("E06", 5), ("E06B", 3), ("E07", 1), ("E09", 1), ("E08", 1)):
        if not (CONFIGS / f"{battery}.json").exists():
            continue
        for c in load_config(battery)["conditions"]:
            jobs += [{"job": f"{battery}/{c['name']}/{k}", "battery": battery, "condition": c, "seed": 800_000 + k} for k in range(per_condition)]
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    run_jobs("E00_physical", build_jobs(), worker, workers=args.workers)
