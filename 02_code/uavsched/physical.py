"""Physical instantiation of the assignment cost and of the communication constraint.

Quantities are in SI units: input size in bits, work in CPU cycles, link rate in
bit/s, processor speed in cycle/s, time in seconds and energy in joules.

Timeline of an offloaded task that starts in slot k:

    release --wait--> k --upload (tau slots)--> k+tau --processing (p slots)--> completion

* The upload holds ``share`` units of the access point in *every* slot it spans.
  Its length depends on k because the link rate changes over time: it is the
  smallest number of slots whose accumulated bits cover the input size.
* Edge processing starts after the upload and holds ``units`` of the server in
  every slot it spans.  Local processing starts at k and holds the onboard CPU.
* The cloud has no compute limit, but its traffic uses the same access link and
  then a backhaul with its own rate and delay.
* The communication term is the time reserved on the shared radio channel.  The
  backhaul is not that resource: its duration counts in the latency and is recorded.
* The energy term is the energy drawn from the UAV battery by onboard computation
  and transmission.  Server energy is always recorded and has its own weight (zero
  unless a battery states otherwise).  Propulsion is not decided here.

Upload and processing are each rounded up to whole slots (conservative); the
relative rounding error of every option is recorded.  Completion, lateness,
occupancy and cost all use the same rounded durations.  Energy uses the
unrounded physical quantities.  Returning the (small) result is not modelled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .instance import CLOUD, EDGE, LOCAL, RES_EDGE, RES_LOCAL, RES_UPLINK, Instance, InstanceBuilder

COST_SCALE = 100.0  # one reference unit of any component, in the cost units of the controlled scenarios
EPS = 1e-9


@dataclass(frozen=True)
class PhysicalTask:
    drone: int
    release: int          # slot
    deadline: int         # slot by which the task must be completed
    priority: float
    critical: bool
    bits: float
    cycles: float
    share: int = 1        # uplink units held while uploading
    units: int = 1        # compute units held while processing


@dataclass(frozen=True)
class Server:
    speed: float          # cycle/s given to one task
    units: int            # tasks (or units) served in parallel
    kappa: float          # effective switched capacitance, J s^2 / cycle^3
    ap: int = 0           # access point through which the server is reached
    cores: int = 1        # cores that share one task; the energy per cycle follows the speed of one core

    def joules(self, cycles: float) -> float:
        return self.kappa * (self.speed / self.cores) ** 2 * cycles


@dataclass(frozen=True)
class System:
    dt: float
    slots: int
    local: Server
    edges: tuple[Server, ...]
    cloud_speed: float
    backhaul_bps: float
    backhaul_delay: float
    tx_power: float                 # W, transmitted while the UAV holds the whole channel
    uplink_units: int               # units per access point and slot
    unit_fraction: float            # fraction of the measured/modelled rate given to one unit
    cloud_aps: tuple[int, ...] = (0,)  # access points that can forward traffic to the cloud
    weights: dict[str, float] = field(default_factory=lambda: dict(latency=1.0, energy=1.0, server_energy=0.0, comm=1.0, late=1.0, wait=1.0))
    refs: dict[str, float] = field(default_factory=dict)  # latency_s, energy_j, server_j, comm_s, late_s


def slots_for(seconds: float, dt: float) -> int:
    return max(1, int(math.ceil(seconds / dt - EPS)))


def build(name: str, system: System, tasks: list[PhysicalTask], rate: np.ndarray, **meta: Any) -> Instance:
    """``rate[d, a, k]``: bit/s of UAV d towards access point a in slot k, using the whole channel."""
    s, K, dt = system, system.slots, system.dt
    n_ap = rate.shape[1]
    if rate.shape[2] < K:
        raise ValueError("the rate series is shorter than the horizon")
    b = InstanceBuilder(name, K)
    for e, server in enumerate(s.edges):
        for k in range(K):
            b.add_cell(RES_EDGE, e, k, server.units)
    for d in sorted({t.drone for t in tasks}):
        for k in range(K):
            b.add_cell(RES_LOCAL, d, k, s.local.units)
    for a in range(n_ap):
        for k in range(K):
            b.add_cell(RES_UPLINK, a, k, s.uplink_units)
    w, ref = s.weights, s.refs

    def add(task, kind, dest, k, upload, process, loads, tx_airtime, held, energy, backhaul_s, ideal):
        completion = k + upload + process
        late = max(0, completion - task.deadline) * dt
        wait = (k - task.release) * dt
        latency = (upload + process) * dt
        cost = COST_SCALE * (
            w["latency"] * latency / ref["latency_s"] + w["wait"] * wait / ref["latency_s"]
            + w["energy"] * (energy["tx"] + energy["local"]) / ref["energy_j"] + w["server_energy"] * energy["edge"] / ref["server_j"]
            + w["comm"] * held / ref["comm_s"]
            + w["late"] * task.priority * late / ref["late_s"])
        b.add_option(kind, dest, k, completion, cost, loads, {
            "wait_s": wait, "upload_s": upload * dt, "process_s": process * dt, "latency_s": latency,
            "tx_j": energy["tx"], "local_j": energy["local"], "edge_j": energy["edge"], "uav_j": energy["tx"] + energy["local"],
            "airtime_s": tx_airtime, "comm_s": held, "backhaul_s": backhaul_s,
            "late_s": late, "weighted_late_s": task.priority * late, "rounding_s": latency - ideal})

    for task in tasks:
        local_time = task.cycles / s.local.speed
        p_local = slots_for(local_time, dt)
        e_local = s.local.joules(task.cycles)
        for k in range(task.release, K - p_local + 1):
            loads = [(b.cell(RES_LOCAL, task.drone, t), 1) for t in range(k, k + p_local)]
            add(task, LOCAL, 0, k, 0, p_local, loads, 0.0, 0.0, {"tx": 0.0, "local": e_local, "edge": 0.0}, 0.0, local_time)

        def uploads(ap: int):
            """(k, slots, live slots before the last one, fraction of the last slot used) for every start slot that can finish."""
            per_slot = rate[task.drone, ap, :K] * s.unit_fraction * task.share * dt
            total = np.concatenate([[0.0], np.cumsum(per_slot)])
            live = np.concatenate([[0], np.cumsum(per_slot > 0)])
            for k in range(task.release, K):
                need = total[k] + task.bits
                end = int(np.searchsorted(total, need - EPS * task.bits, side="left"))
                if end > K:
                    break
                last = per_slot[end - 1]
                used = 1.0 if last <= 0 else 1.0 - max(0.0, total[end] - need) / last
                yield k, end - k, int(live[end - 1] - live[k]), used

        targets = [(EDGE, 1 + e, server.ap, server) for e, server in enumerate(s.edges)] + [(CLOUD, 1 + len(s.edges) + j, ap, None) for j, ap in enumerate(s.cloud_aps)]
        for kind, dest, ap, server in targets:
            if server is not None:
                compute, backhaul_s = task.cycles / server.speed, 0.0
                joules = server.joules(task.cycles)
            else:
                backhaul_s = task.bits / s.backhaul_bps
                compute = task.cycles / s.cloud_speed + backhaul_s + s.backhaul_delay
                joules = 0.0  # cloud energy is outside the UAV-edge system and is not counted
            p = slots_for(compute, dt)
            for k, tau, before, used in uploads(ap):
                if k + tau + p > K:
                    continue
                loads = [(b.cell(RES_UPLINK, ap, t), task.share) for t in range(k, k + tau)]
                if server is not None:
                    loads += [(b.cell(RES_EDGE, dest - 1, t), task.units) for t in range(k + tau, k + tau + p)]
                fraction = s.unit_fraction * task.share
                airtime = (before + used) * dt * fraction       # full-channel seconds transmitting; none while the link is down
                held = tau * dt * fraction                      # full-channel seconds reserved
                add(task, kind, dest, k, tau, p, loads, airtime, held,
                    {"tx": s.tx_power * airtime, "local": 0.0, "edge": joules}, backhaul_s,
                    (tau - 1 + used) * dt + compute)
        b.close_task(task.release, task.deadline, task.priority, task.critical)
    return b.build(source="physical", dt=dt, uplink_units=s.uplink_units, **meta)


# --------------------------------------------------------------------------- pressure indicators

def pressure(inst: Instance, windows: tuple[int, ...] = (1, 2, 4)) -> dict[str, float]:
    """Contention indicators computed from the instance alone, before any solver runs.

    For each family, the demand of a task is the occupancy (units x slots) of its
    cheapest option in that family.  ``avg`` divides total demand by total capacity.
    ``peak_w`` is the largest ratio, over windows of w consecutive slots, between the
    demand of tasks whose cheapest option starts in the window and the capacity of the
    window.  Ratios above one mean that the tasks cannot all have their first choice.
    """
    out: dict[str, float] = {}
    width = np.diff(inst.load_ptr)
    label_slot = np.array([c[2] for c in inst.cell_label])
    for family, name in enumerate(("edge", "local", "uplink")):
        in_family = inst.res == family
        if not in_family.any():
            continue
        capacity = np.zeros(inst.slots)
        np.add.at(capacity, label_slot[in_family], inst.cap[in_family])
        demand = np.zeros(inst.slots)
        kind = EDGE if family in (RES_EDGE, RES_UPLINK) else LOCAL
        for a, b in zip(inst.opt_ptr[:-1], inst.opt_ptr[1:]):
            own = np.flatnonzero(inst.kind[a:b] == kind) + a
            if not len(own):
                continue
            o = own[np.argmin(inst.obj[own])]
            for p in range(inst.load_ptr[o], inst.load_ptr[o] + width[o]):
                c = inst.load_cell[p]
                if inst.res[c] == family:
                    demand[label_slot[c]] += inst.load_amt[p]
        out[f"avg_{name}"] = float(demand.sum() / capacity.sum())
        for w in windows:
            if w <= inst.slots:
                kernel = np.ones(w)
                ratio = np.convolve(demand, kernel, "valid") / np.convolve(capacity, kernel, "valid")
                out[f"peak{w}_{name}"] = float(ratio.max())
    return out
