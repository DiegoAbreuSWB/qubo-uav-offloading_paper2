"""E08 -- link of the AERPAW Ericsson 5G flights, one regime per scarce resource.

Measured: received power of the 5G reference signals, 5G interruptions and downlink goodput
along two flights over the same route.  Derived: the uplink rate, from the received power by
channel reciprocity (``uplink``); the data set has no uplink throughput.  Modelled: tasks,
deadlines, processors and energy.

Usage: python -m batteries.e08_ericsson [--calibrate | --ratio]
"""

from __future__ import annotations

import json

import numpy as np

from batteries import phys
from batteries.e07_flypaw import execute
from uavsched import physical as ph
from uavsched import workloads as wl
from uavsched.instance import BASE_PENALTY, evaluate
from uavsched.runner import ROOT, load_config

CFG = load_config("E08")
DATA = json.loads((ROOT / "04_data" / "processed" / "ericsson" / "flights.json").read_text(encoding="utf-8"))
OTHER = {"yaw45": "yaw315", "yaw315": "yaw45"}
PLANS = ("window mean", "other flight")


def uplink(rsrp_dbm: np.ndarray, model: dict) -> np.ndarray:
    """Uplink rate in bit/s from the received power of the downlink reference signals (nan: 5G leg down, no rate).

    The carrier is time-division duplex, so both directions have the same channel gain, antennas
    included: gain = received power / power sent per subcarrier.  The rate is the delivered part of
    the Shannon rate during the share of the time that the carrier gives to the uplink.
    """
    m = model
    sent_dbm = 10 * np.log10(1e3 * m["station_power_w"] / m["subcarriers"])
    noise_dbm = -174.0 + m["noise_figure_db"] + 10 * np.log10(m["bandwidth_hz"])
    snr = 10 ** ((10 * np.log10(1e3 * m["modem_power_w"]) + (rsrp_dbm - sent_dbm) - noise_dbm) / 10)
    return np.nan_to_num(m["uplink_time_share"] * m["efficiency"] * m["bandwidth_hz"] * np.log2(1.0 + snr), nan=0.0)


def link(flight: str, window: int, kind: str) -> np.ndarray:
    """Rate series of one window in bit/s: ``uplink`` (derived) or ``downlink`` (measured, used as if it were uplink)."""
    per = int(DATA["window_s"] / DATA["slot_s"])
    cut = slice(window * per, (window + 1) * per)
    if kind == "downlink":
        return np.array(DATA["flights"][flight]["downlink_mbps"][cut]) * 1e6
    return uplink(np.array(DATA["flights"][flight]["nr_rsrp_dbm"][cut], dtype=float), CFG["uplink_model"])


def parts(condition: dict, seed: int, known: str = "link"):
    """``known``: what the planner sees -- the link itself, its mean over the window, or the link of the other flight."""
    window = seed % DATA["windows"]  # consecutive seeds go round the windows of the flight
    rate = link(OTHER[condition["flight"]] if known == "other flight" else condition["flight"], window, condition["link"]) * condition.get("rate_factor", 1.0)
    if known == "window mean":
        rate = np.full(len(rate), rate.mean())
    system = wl.system_from({**CFG["system"], **condition.get("system", {})})
    tasks = wl.make_tasks(seed, {**CFG["tasks"], **condition["tasks"]}, system.dt, CFG["nominal"])
    return system, tasks, rate[None, None, :]


def make(condition: dict, seed: int, known: str = "link"):
    system, tasks, rate = parts(condition, seed, known)
    return ph.build(condition["name"], system, tasks, rate), {"flight_window": seed % DATA["windows"], "mean_rate_mbps": float(rate.mean() / 1e6), "outage_s": float((rate == 0).sum() * system.dt)}


def relaxed(condition: dict, seed: int, limit_s: float) -> dict[str, float]:
    """Optimum when one resource is no longer scarce: shows which one limits the condition."""
    system, tasks, rate = parts(condition, seed)
    out = {}
    for name, change in {"uplink": {"uplink_units": len(tasks)}, "edge": {"edges": tuple(ph.Server(e.speed, len(tasks), e.kappa, e.ap, e.cores) for e in system.edges)}}.items():
        exact = phys.exact_optimum(ph.build("relaxed", ph.System(**{**system.__dict__, **change}), tasks, rate), limit_s)
        out[f"optimum_free_{name}"], out[f"status_free_{name}"] = exact["cost"], exact["status"]
    return out


def worker(job: dict) -> list[dict]:
    condition, solver = job["condition"], phys.solver_of(CFG, job["condition"])
    inst, extra = make(condition, job["seed"])
    if "calibration" in job:
        return phys.calibration_rows(inst, condition["name"], job["seed"], job["calibration"], solver)
    tuned = phys.settings("E08", condition["name"])
    scale = tuned["penalty_scale"]
    base = {"condition": condition["name"], "flight": condition["flight"], "regime": condition["regime"], "link": condition["link"] + (f" x{condition['rate_factor']:g}" if "rate_factor" in condition else ""), "load": condition["tasks"]["tasks"], "information": "full horizon", **extra}
    rows = phys.solve(inst, {**base, **relaxed(condition, job["seed"], solver["milp_time_limit_s"])}, job["seed"], solver, tuned)
    exact = {k: rows[0][k] for k in ("milp_status", "milp_cost", "milp_bound")}
    for known in PLANS if condition.get("plans") else ():
        # Information control: the plan sees another link and is carried out on the one of this flight.
        plan, _ = make(condition, job["seed"], known)
        for row in phys.solve(plan, {}, job["seed"], solver, tuned):
            executed, moved = execute(plan, np.asarray(row["assignment"]), inst)
            rows.append({**base, "condition": f"{condition['name']}-{known.replace(' ', '_')}", "information": known, "seed": job["seed"], "tasks": inst.n_tasks, "digest": wl.digest(inst), "plan_digest": row["digest"], **tuned,
                         "plan_status": row["milp_status"], "method": row["method"], **exact, "planned_cost": row["cost"], "planned_feasible": row["feasible"], "moved_onboard": moved, **evaluate(inst, executed, BASE_PENALTY * scale)})
    return rows


if __name__ == "__main__":
    phys.main("E08", CFG["conditions"], make, worker)
