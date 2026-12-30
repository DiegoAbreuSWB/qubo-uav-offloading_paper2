"""Trajectories, radio link and task generators for the physical batteries.

Each instance is described by one integer seed.  Trajectories, task attributes,
release times and priorities use separate random streams, so that changing one
experimental factor (uplink capacity, cost weights, release order, server speeds)
leaves every other random quantity of the instance unchanged.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .instance import Instance
from .physical import PhysicalTask, Server, System

LIGHT = 299_792_458.0
STREAMS = {"trajectory": 1, "size": 2, "work": 3, "release": 4, "priority": 5, "uav": 6, "order": 7, "sample": 8, "index": 9}
MB = 8e6  # bits


def stream(seed: int, name: str, *part: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), STREAMS[name], *part])


# --------------------------------------------------------------------------- radio link

@dataclass(frozen=True)
class Radio:
    bandwidth_hz: float
    tx_power_w: float
    carrier_hz: float
    noise_figure_db: float
    efficiency: float        # share of the Shannon rate that is delivered to the application


def los_rate(position: np.ndarray, ap: np.ndarray, radio: Radio) -> np.ndarray:
    """Free-space line-of-sight rate.  position[d, k, xyz], ap[a, xyz] -> rate[d, a, k] in bit/s."""
    distance = np.linalg.norm(position[:, None, :, :] - ap[None, :, None, :], axis=-1)
    gain = (LIGHT / (4 * math.pi * radio.carrier_hz * np.maximum(distance, 1.0))) ** 2
    noise_w = 10 ** ((-174.0 + radio.noise_figure_db - 30.0) / 10) * radio.bandwidth_hz
    return radio.efficiency * radio.bandwidth_hz * np.log2(1.0 + radio.tx_power_w * gain / noise_w)


# --------------------------------------------------------------------------- trajectories

def waypoint_hover(seed: int, uavs: int, slots: int, dt: float, area_m: float, altitude_m: float,
                   speed: tuple[float, float], hover_s: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """External trajectories: fly to a uniform waypoint at constant speed, hover, repeat.

    A speed range of (0, 0) keeps every UAV hovering at its starting point.  Each UAV has
    its own random stream, so it starts at the same place whether it moves or not.
    Returns the position at the middle of every slot and the ground speed in it.
    """
    times = (np.arange(slots) + 0.5) * dt
    position = np.empty((uavs, slots, 3))
    velocity = np.zeros((uavs, slots))
    for d in range(uavs):
        rng = stream(seed, "trajectory", d)
        t, here = 0.0, rng.uniform(0, area_m, 2)
        knots, points, speeds = [0.0], [here], []
        while t < times[-1] and speed[1] > 0:
            target, v = rng.uniform(0, area_m, 2), rng.uniform(*speed)
            t += max(float(np.linalg.norm(target - here)) / v, 1e-6)
            knots.append(t), points.append(target), speeds.append(v)
            t += rng.uniform(*hover_s)
            knots.append(t), points.append(target), speeds.append(0.0)
            here = target
        knots, points = np.array(knots), np.array(points)
        speeds = speeds or [0.0]
        for axis in range(2):
            position[d, :, axis] = np.interp(times, knots, points[:, axis])
        velocity[d] = np.array(speeds)[np.searchsorted(knots, times, side="right") - 1]
    position[:, :, 2] = altitude_m
    return position, velocity


def propulsion_power(v: np.ndarray) -> np.ndarray:
    """Rotary-wing propulsion power in W (Zeng, Xu and Zhang, IEEE TWC 18(4), 2019) for that paper's 20 N example UAV."""
    blade, induced, tip, v0, drag, rho, solidity, disc = 79.86, 88.63, 120.0, 4.03, 0.6, 1.225, 0.05, 0.503
    return (blade * (1 + 3 * v ** 2 / tip ** 2)
            + induced * np.sqrt(np.sqrt(1 + v ** 4 / (4 * v0 ** 4)) - v ** 2 / (2 * v0 ** 2))
            + 0.5 * drag * rho * solidity * disc * v ** 3)


# --------------------------------------------------------------------------- tasks

def priorities(seed: int, critical: np.ndarray) -> np.ndarray:
    """Published convention: 1 or 2 for ordinary tasks (alternating), U(8, 11) for critical ones."""
    rng = stream(seed, "priority")
    draw = 8.0 + 3.0 * rng.random(len(critical))
    ordinary = np.cumsum(~critical) % 2
    return np.where(critical, draw, np.where(ordinary == 1, 1.0, 2.0))


def burst_releases(seed: int, critical: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """Release slots.

    ``adversarial``: ordinary tasks arrive first, critical ones later in short bursts.
    ``uncorrelated``: the same release slots, randomly reassigned to tasks, so that
    criticality no longer depends on arrival time while the arrival profile is identical.
    """
    rng = stream(seed, "release")
    n, n_crit = len(critical), int(critical.sum())
    lo, hi = spec["ordinary_window"]
    release = np.empty(n, dtype=np.int64)
    release[~critical] = rng.integers(lo, hi, n - n_crit)
    starts = np.sort(rng.integers(spec["burst_start"][0], spec["burst_start"][1], spec["bursts"]))
    release[critical] = starts[np.arange(n_crit) % spec["bursts"]] + rng.integers(0, spec["burst_slots"], n_crit)
    if spec["order"] == "uncorrelated":
        release = stream(seed, "order").permutation(release)
    elif spec["order"] != "adversarial":
        raise ValueError(spec["order"])
    return release


def nominal_seconds(bits: np.ndarray, cycles: np.ndarray, nominal: dict[str, float]) -> np.ndarray:
    """Unloaded edge completion time at the nominal per-upload rate and server speed.

    It only sets the deadlines.  It does not use the realised link, so deadlines are
    mission requirements fixed in advance and not a function of the channel.
    """
    return bits / nominal["upload_bps"] + cycles / nominal["edge_hz"]


def make_tasks(seed: int, spec: dict[str, Any], dt: float, nominal: dict[str, float]) -> list[PhysicalTask]:
    """Tasks in random order, as in the published generator: ties of the greedy rules carry no information."""
    n = spec["tasks"]
    critical = np.zeros(n, dtype=bool)
    critical[n - spec["critical"]:] = True
    bits = stream(seed, "size").uniform(*spec["size_mb"], n) * MB
    u = stream(seed, "work").random(n)
    lo, hi = spec["cycles_per_bit"]
    cycles = bits * (lo + (hi - lo) * u)
    release = burst_releases(seed, critical, spec)
    weight = priorities(seed, critical)
    if "tolerance_s" in spec:  # absolute tolerance, as in the scenario that follows the related work
        t = stream(seed, "sample").uniform(*spec["tolerance_s"], n)
        allowed = np.where(critical, t, t * spec.get("ordinary_tolerance_factor", 1.0))
    else:
        allowed = nominal_seconds(bits, cycles, nominal) * np.where(critical, spec["slack"]["critical"], spec["slack"]["ordinary"])
    deadline = release + np.maximum(1, np.ceil(allowed / dt - 1e-9)).astype(np.int64)
    uav = stream(seed, "uav").permutation(n) % spec["uavs"]
    return [PhysicalTask(int(uav[i]), int(release[i]), int(deadline[i]), float(weight[i]), bool(critical[i]), float(bits[i]), float(cycles[i])) for i in stream(seed, "index").permutation(n)]


def change_slot(tasks: list[PhysicalTask], old_dt: float, new_dt: float) -> list[PhysicalTask]:
    """Same tasks in seconds on another slot length: releases round up, deadlines round down."""
    if new_dt == old_dt:
        return tasks
    ratio = old_dt / new_dt
    out = []
    for t in tasks:
        release = math.ceil(t.release * ratio - 1e-9)
        out.append(replace(t, release=release, deadline=max(release + 1, math.floor(t.deadline * ratio + 1e-9))))
    return out


# --------------------------------------------------------------------------- system from a configuration

def system_from(cfg: dict[str, Any], **override: Any) -> System:
    c = {**cfg, **override}
    servers = tuple(Server(speed=s["ghz"] * 1e9, units=s["units"], kappa=c["kappa"], ap=s.get("ap", 0), cores=s.get("cores", 1)) for s in c["edges"])
    return System(dt=c["dt_s"], slots=c["slots"], local=Server(speed=c["uav_ghz"] * 1e9, units=c.get("uav_units", 1), kappa=c["kappa"], cores=c.get("uav_cores", 1)), edges=servers,
                  cloud_speed=c["cloud_ghz"] * 1e9, backhaul_bps=c["backhaul_mbps"] * 1e6, backhaul_delay=c["backhaul_delay_s"],
                  tx_power=c["tx_power_w"], uplink_units=c["uplink_units"], unit_fraction=c["unit_fraction"],
                  cloud_aps=tuple(c.get("cloud_aps", [0])), weights=dict(c["weights"]), refs=dict(c["refs"]))


def digest(inst: Instance) -> str:
    """Fingerprint of an instance: identical for every solver and every re-run."""
    h = hashlib.sha256()
    for a in (inst.opt_ptr, inst.kind, inst.dest, inst.slot, inst.completion, inst.load_ptr, inst.load_cell, inst.load_amt, inst.cap):
        h.update(a.tobytes())
    h.update(np.round(inst.obj, 6).tobytes())
    return h.hexdigest()[:16]
