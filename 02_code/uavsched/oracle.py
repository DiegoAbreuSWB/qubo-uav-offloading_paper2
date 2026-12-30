"""Independent re-implementation of the physical model, used only for validation.

Nothing here imports the option builder, the kernels or the vectorised evaluator.
Times are simulated slot by slot in plain Python, occupancy is counted from the
decisions (destination, start slot), and optima are found by enumeration.
"""

from __future__ import annotations

import itertools
import math


def simulate(system, task, rate, kind: str, index: int, start: int):
    """Outcome of one decision, or None when it does not fit the horizon.

    kind: 'local', 'edge' or 'cloud'; index: server number or position in ``cloud_aps``.
    """
    dt, w, ref = system.dt, system.weights, system.refs
    if start < task.release:
        return None
    use: dict[tuple, int] = {}
    if kind == "local":
        need = max(1, math.ceil(task.cycles / system.local.speed / dt - 1e-9))
        for t in range(start, start + need):
            use[("local", task.drone, t)] = 1
        end, airtime, held = start + need, 0.0, 0.0
        per_core = system.local.speed / system.local.cores
        uav_j, edge_j = system.local.kappa * per_core * per_core * task.cycles, 0.0
    else:
        ap = system.edges[index].ap if kind == "edge" else system.cloud_aps[index]
        left, t, portion, live = task.bits, start, 1.0, 0
        while left > 1e-9 * task.bits:
            if t >= system.slots:
                return None
            sent = float(rate[task.drone][ap][t]) * system.unit_fraction * task.share * dt
            portion = 1.0 if sent <= left else left / sent
            left -= sent
            live += sent > 0 and left > 1e-9 * task.bits  # slots with a link, the last one apart
            use[("uplink", ap, t)] = task.share
            t += 1
        upload = t - start
        fraction = system.unit_fraction * task.share
        airtime = (live + portion) * dt * fraction
        held = upload * dt * fraction
        if kind == "edge":
            server = system.edges[index]
            seconds = task.cycles / server.speed
            edge_j = server.kappa * (server.speed / server.cores) * (server.speed / server.cores) * task.cycles
        else:
            seconds, edge_j = task.cycles / system.cloud_speed + task.bits / system.backhaul_bps + system.backhaul_delay, 0.0
        need = max(1, math.ceil(seconds / dt - 1e-9))
        end = t + need
        if kind == "edge":
            for q in range(t, end):
                use[("edge", index, q)] = task.units
        uav_j = system.tx_power * airtime
    if end > system.slots:
        return None
    late = max(0, end - task.deadline) * dt
    cost = 100.0 * (w["latency"] * (end - start) * dt / ref["latency_s"] + w["wait"] * (start - task.release) * dt / ref["latency_s"]
                    + w["energy"] * uav_j / ref["energy_j"] + w["server_energy"] * edge_j / ref["server_j"] + w["comm"] * held / ref["comm_s"]
                    + w["late"] * task.priority * late / ref["late_s"])
    return {"cost": cost, "end": end, "use": use, "uav_j": uav_j, "edge_j": edge_j, "late": late}


def decisions(system):
    return [("local", 0)] + [("edge", e) for e in range(len(system.edges))] + [("cloud", j) for j in range(len(system.cloud_aps))]


def options(system, task, rate):
    """Every admissible decision of a task: {(kind, index, start): outcome}."""
    found = {}
    for kind, index in decisions(system):
        for start in range(task.release, system.slots):
            r = simulate(system, task, rate, kind, index, start)
            if r is not None:
                found[(kind, index, start)] = r
    return found


def capacity(system, cell) -> int:
    kind, index, _ = cell
    return {"local": lambda: system.local.units, "edge": lambda: system.edges[index].units, "uplink": lambda: system.uplink_units}[kind]()


def check(system, chosen: list[dict]):
    """Total cost and total capacity excess of a set of simulated decisions."""
    use: dict[tuple, int] = {}
    for r in chosen:
        for cell, amount in r["use"].items():
            use[cell] = use.get(cell, 0) + amount
    excess = {"edge": 0, "local": 0, "uplink": 0}
    for cell, amount in use.items():
        excess[cell[0]] += max(0, amount - capacity(system, cell))
    return sum(r["cost"] for r in chosen), excess


def enumerate_optimum(system, tasks, rate):
    """Cheapest capacity-feasible schedule over the full Cartesian product of decisions."""
    lists = [sorted(options(system, t, rate).values(), key=lambda r: r["cost"]) for t in tasks]
    floor = [sum(l[0]["cost"] for l in lists[i:]) for i in range(len(lists) + 1)]
    best, visited = [math.inf], [0]

    def extend(i, cost, use):
        if i == len(lists):
            best[0] = min(best[0], cost)
            return
        for r in lists[i]:
            if cost + r["cost"] + floor[i + 1] >= best[0] - 1e-12:
                break  # costs are sorted: no later decision of this task can improve
            visited[0] += 1
            if all(use.get(c, 0) + a <= capacity(system, c) for c, a in r["use"].items()):
                new = dict(use)
                for c, a in r["use"].items():
                    new[c] = new.get(c, 0) + a
                extend(i + 1, cost + r["cost"], new)

    extend(0, 0.0, {})
    return best[0], visited[0]


def product_size(system, tasks, rate) -> int:
    return math.prod(len(options(system, t, rate)) for t in tasks)


def full_product_optimum(system, tasks, rate):
    """No pruning at all: only for very small recuts."""
    lists = [list(options(system, t, rate).values()) for t in tasks]
    best = math.inf
    for combo in itertools.product(*lists):
        cost, excess = check(system, combo)
        if cost < best and not any(excess.values()):
            best = cost
    return best
