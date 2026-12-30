"""E00b -- validation of the explicit slack-expanded QUBO by full enumeration.

Micro-instances small enough to enumerate every binary vector (assignment and
slack bits together).  Three families: ``unit`` (unit durations and demands),
``multislot`` (durations 1-2, demands 1-2, capacities 1-2) and ``uplink``
(physical model in which the access capacity changes the optimum).

For each instance the script checks, against references that never read the QUBO:
1. min QUBO energy == MILP optimum == branch-and-bound optimum, and every
   minimiser decodes to a feasible schedule;
2. for *every* one-hot assignment, the minimum over the slack bits equals the
   assignment cost plus M times the squared capacity excess (the energy used by
   the annealers), so feasible schedules carry no penalty;
3. the same minimum when the penalty weights are scaled down or up (sensitivity
   of the explicit QUBO, reported in E02).

Usage: python -m batteries.e00_qubo
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools

import numpy as np

from uavsched import physical as ph
from uavsched import qubo
from uavsched import solvers as sv
from uavsched.instance import CLOUD, EDGE, LOCAL, RES_EDGE, RES_LOCAL, RES_UPLINK, InstanceBuilder, evaluate
from uavsched.runner import run_jobs

FAMILIES = ("unit", "multislot", "uplink")
PER_FAMILY = 40
MAX_BITS = 25
FACTORS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def controlled(rng: np.random.Generator, multislot: bool):
    """Three tasks of one UAV, one edge server and an uncapacitated cloud."""
    slots = 3
    edge_cap, local_cap = (int(rng.integers(1, 3)), int(rng.integers(1, 3))) if multislot else (1, 1)
    b = InstanceBuilder("micro", slots)
    for k in range(slots):
        b.add_cell(RES_EDGE, 0, k, edge_cap)
        b.add_cell(RES_LOCAL, 0, k, local_cap)
    for i in range(3):
        release = int(rng.integers(0, 2))
        critical = i == 2
        priority = float(rng.uniform(8, 11)) if critical else float(rng.integers(1, 3))
        deadline = int(rng.integers(release + 1, slots + 1))
        demand = int(rng.integers(1, 1 + min(edge_cap, local_cap))) if multislot else 1
        base = {LOCAL: rng.uniform(10, 150), EDGE: rng.uniform(1, 10), CLOUD: rng.uniform(40, 200)}
        for kind, dest in ((LOCAL, 0), (EDGE, 1), (CLOUD, 2)):
            p = int(rng.integers(1, 3)) if multislot else 1
            for k in range(release, slots - p + 1):
                cost = base[kind] + 5.0 * (k - release) + 100.0 * priority * max(0, k + p - deadline)
                family = {LOCAL: RES_LOCAL, EDGE: RES_EDGE}.get(kind)
                loads = [] if family is None else [(b.cell(family, 0, t), demand) for t in range(k, k + p)]
                b.add_option(kind, dest, k, k + p, cost, loads)
        b.close_task(release, deadline, priority, critical)
    return b.build()


def uplink(rng: np.random.Generator):
    """Two tasks compete for one access unit; uploads may span two slots.

    The onboard energy constant is ten times the one of the batteries, so that offloading
    pays off and the access unit, not the onboard processor, is the scarce resource."""
    slots = 4
    system = ph.System(dt=1.0, slots=slots, local=ph.Server(1.0e9, 1, 1e-26), edges=(ph.Server(8.0e9, 2, 1e-28),),
                       cloud_speed=2.0e10, backhaul_bps=1.0e8, backhaul_delay=0.05, tx_power=0.5, uplink_units=1, unit_fraction=1.0,
                       refs={"latency_s": 2.0, "energy_j": 3.0, "server_j": 15.0, "comm_s": 1.0, "late_s": 1.0})
    tasks = []
    for i in range(2):
        release = int(rng.integers(0, 2))
        tasks.append(ph.PhysicalTask(0, release, min(slots, release + int(rng.integers(2, 4))), 9.0 if i else 1.0, bool(i),
                                     bits=float(rng.uniform(4e6, 18e6)), cycles=float(rng.uniform(1.0e9, 2.5e9))))
    rate = rng.uniform(6e6, 14e6, size=(1, 1, slots))
    return ph.build("micro", system, tasks, rate)


def uplink_decides(inst) -> bool:
    """Does the optimum change when the access capacity is lifted?"""
    free = dataclasses.replace(inst, cap=np.where(inst.res == RES_UPLINK, 10**6, inst.cap))
    bound, lifted = sv.exact_milp(inst, 30.0), sv.exact_milp(free, 30.0)
    return bound["status"] == lifted["status"] == "optimal" and lifted["cost"] < bound["cost"] - 1e-6


def generate(family: str, seed: int):
    """First draw that fits the enumeration limit (and, for ``uplink``, whose optimum the
    access capacity changes); the number of rejected draws is reported."""
    for attempt in itertools.count():
        rng = np.random.default_rng([seed, attempt])
        try:
            inst = uplink(rng) if family == "uplink" else controlled(rng, family == "multislot")
        except ValueError:
            continue
        model = qubo.build(inst, 1.0, np.ones(3))
        if model.n <= MAX_BITS and (family != "uplink" or uplink_decides(inst)):
            return inst, attempt


def worker(job: dict) -> list[dict]:
    inst, attempt = generate(job["family"], job["seed"])
    milp, bnb = sv.exact_milp(inst, 30.0), sv.exact_bnb(inst)
    row = {"family": job["family"], "seed": job["seed"], "rejected_draws": attempt, "tasks": inst.n_tasks,
           "assignment_vars": inst.n_options, "milp_status": milp["status"], "milp_cost": milp["cost"],
           "bnb_status": bnb["status"], "bnb_cost": bnb["cost"]}
    if milp["status"] != "optimal":
        return [{**row, "factor": None, "note": "no feasible schedule exists; not enumerated"}]
    # Costs are non-negative, so any weight above the cost of one feasible schedule is sufficient.
    greedy = [evaluate(inst, sv.run_greedy(inst, r)) for r in sv.GREEDY]
    feasible = [g["cost"] for g in greedy if g["feasible"]] + [milp["cost"]]
    safe = max(feasible) + 1.0
    out = []
    for factor in FACTORS:
        weight = factor * safe
        model = qubo.build(inst, weight, np.full(3, weight))
        minimum, states = qubo.brute_force(model, MAX_BITS)
        decoded = [qubo.decode(inst, model, u) for u in states]
        valid = [d is not None and evaluate(inst, d)["feasible"] for d in decoded]
        costs = [evaluate(inst, d)["cost"] for d, ok in zip(decoded, valid) if ok]
        entry = {**row, "factor": factor, "weight": weight, "variables": model.n, "states": 2 ** model.n,
                 "min_energy": minimum, "n_minimisers": len(states), "all_minimisers_feasible": all(valid),
                 "any_onehot_violation": any(d is None for d in decoded),
                 "matches_milp": bool(all(valid) and abs(minimum - milp["cost"]) < 1e-6 and all(abs(c - milp["cost"]) < 1e-6 for c in costs))}
        if factor == 1.0:
            worst = 0.0
            count = violated = 0
            pen = np.full(3, weight)
            for combo in itertools.product(*[inst.options_of(i) for i in range(inst.n_tasks)]):
                reference = evaluate(inst, np.array(combo), pen)
                slack_n = model.n - model.n_x
                bits = ((np.arange(2 ** slack_n)[:, None] >> np.arange(slack_n)) & 1).astype(float)
                u = np.zeros((len(bits), model.n))
                u[:, list(combo)] = 1.0
                u[:, model.n_x:] = bits
                worst = max(worst, abs(float(model.energy(u).min()) - reference["energy"]))
                count += 1
                violated += not reference["feasible"]
            entry.update(assignments_checked=count, infeasible_assignments=violated, max_energy_error=worst)
        out.append(entry)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    jobs = [{"job": f"{f}/{k}", "family": f, "seed": 9_000 + 100 * a + k} for a, f in enumerate(FAMILIES) for k in range(PER_FAMILY)]
    run_jobs("E00_qubo", jobs, worker, workers=args.workers)
