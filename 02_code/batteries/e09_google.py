"""E09 -- arrivals and demands of the Google 2011 cluster trace.

From the trace: submission times, requested CPU, priority and scheduling class.
Modelled: input sizes, deadline factors, the conversion of a CPU request into
cycles, the time compression, the UAV that owns each task, the link and the servers.

Usage: python -m batteries.e09_google [--calibrate | --ratio]
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from batteries import phys
from uavsched import physical as ph
from uavsched import workloads as wl
from uavsched.physical import PhysicalTask
from uavsched.runner import ROOT, load_config

CFG = load_config("E09")


@lru_cache(maxsize=1)
def trace() -> pd.DataFrame:
    return pd.read_csv(ROOT / "04_data" / "processed" / "google2011" / "tasks_selected_windows.csv.gz")


def sample(condition: dict, seed: int) -> pd.DataFrame:
    """Thins one window to n tasks; inside each stratum every task is equally likely, so bursts are kept."""
    window = trace()[trace().window == condition["window"]].reset_index(drop=True)
    rng = np.random.default_rng([seed, wl.STREAMS["sample"], int(condition["window"])])
    n, production = condition["tasks"], window.priority.to_numpy() >= CFG["mapping"]["critical_priority"]
    if condition["thinning"] == "stratified":
        n_crit = int(round(CFG["mapping"]["critical_share"] * n))
        pick = np.concatenate([rng.choice(np.flatnonzero(~production), n - n_crit, replace=False), rng.choice(np.flatnonzero(production), n_crit, replace=False)])
    else:
        pick = rng.choice(len(window), n, replace=False)
    return window.loc[np.sort(pick)].reset_index(drop=True)


@lru_cache(maxsize=None)
def expected_request(window: int, n: int, thinning: str) -> float:
    """Mean CPU request of a sampled task under the sampling of the condition."""
    pool = trace()[trace().window == window]
    production = pool.priority >= CFG["mapping"]["critical_priority"]
    if thinning != "stratified":
        return float(pool.cpu.mean())
    share = round(CFG["mapping"]["critical_share"] * n) / n
    return float(share * pool.cpu[production].mean() + (1 - share) * pool.cpu[~production].mean())


def parts(condition: dict, seed: int):
    m, t = CFG["mapping"], CFG["trajectory"]
    system = wl.system_from(CFG["system"])
    chosen = sample(condition, seed)
    n = len(chosen)
    position, speed = wl.waypoint_hover(seed, m["uavs"], system.slots, system.dt, t["area_m"], t["altitude_m"], tuple(t["speed_mps"]), tuple(t["hover_s"]))
    rate = wl.los_rate(position, np.array(CFG["access_points_m"], dtype=float), wl.Radio(**CFG["radio"]))
    bits = wl.stream(seed, "size").uniform(*m["size_mb"], n) * wl.MB
    cycles = m["mean_gcycles"] * 1e9 * chosen.cpu.to_numpy() / expected_request(condition["window"], n, condition["thinning"])
    release = np.floor(chosen.offset_s.to_numpy() / m["time_compression"] / system.dt + 1e-9).astype(int)
    critical = chosen.priority.to_numpy() >= m["critical_priority"]
    slack = np.array([m["slack_by_scheduling_class"][str(int(c))] for c in chosen.sched_class])
    deadline = release + np.maximum(1, np.ceil(wl.nominal_seconds(bits, cycles, CFG["nominal"]) * slack / system.dt - 1e-9)).astype(int)
    weight = np.where(critical, 8.0 + 3.0 * wl.stream(seed, "priority").random(n), np.where(chosen.priority.to_numpy() <= m["free_priority_max"], 1.0, 2.0))
    uav = wl.stream(seed, "uav").permutation(n) % m["uavs"]
    tasks = [PhysicalTask(int(uav[i]), int(release[i]), int(deadline[i]), float(weight[i]), bool(critical[i]), float(bits[i]), float(cycles[i])) for i in range(n)]
    return system, tasks, rate, {"flight_j": float(wl.propulsion_power(speed).sum() * system.dt), "n_critical": int(critical.sum()),
                                 "peak_arrivals_per_s": int(np.bincount((release * system.dt).astype(int)).max()), "distinct_jobs": int(chosen.job.nunique())}


def make(condition: dict, seed: int):
    system, tasks, rate, extra = parts(condition, seed)
    return ph.build(condition["name"], system, tasks, rate), extra


def worker(job: dict) -> list[dict]:
    condition = job["condition"]
    inst, extra = make(condition, job["seed"])
    if "calibration" in job:
        return phys.calibration_rows(inst, condition["name"], job["seed"], job["calibration"], phys.solver_of(CFG, condition))
    base = {"condition": condition["name"], "window": condition["window"], "class": condition["class"], "thinning": condition["thinning"], "load": condition["tasks"], **extra}
    return phys.solve(inst, base, job["seed"], phys.solver_of(CFG, condition), phys.settings("E09", condition["name"]))


if __name__ == "__main__":
    phys.main("E09", CFG["conditions"], make, worker)
