"""E07 -- replay of the link measured in the AERPAW FlyPaw flights.

Measured: receiver goodput of the drone-to-base-station iperf tests, radio-link
failures and their time order.  Modelled: tasks, deadlines, processors and energy.

Usage: python -m batteries.e07_flypaw [--calibrate | --ratio]
"""

from __future__ import annotations

import json

import numpy as np

from batteries import phys
from uavsched import physical as ph
from uavsched import workloads as wl
from uavsched.instance import BASE_PENALTY, LOCAL, evaluate
from uavsched.runner import ROOT, load_config

CFG = load_config("E07")
WINDOWS = {w["id"]: w for w in json.loads((ROOT / "04_data" / "processed" / "flypaw" / "windows.json").read_text(encoding="utf-8"))["windows"]}


def parts(condition: dict, seed: int, link: str | None = None):
    measured = np.array(WINDOWS[condition["window"]]["mbps"]) * 1e6
    rate = measured if (link or condition["link"]) == "measured" else np.full(len(measured), measured.mean())
    system = wl.system_from(CFG["system"])
    tasks = wl.make_tasks(seed, {**CFG["tasks"], **condition["tasks"]}, system.dt, CFG["nominal"])
    return system, tasks, rate[None, None, :]


def make(condition: dict, seed: int, link: str | None = None):
    system, tasks, rate = parts(condition, seed, link)
    outage = WINDOWS[condition["window"]]["outage_s"] if (link or condition["link"]) == "measured" else 0.0
    return ph.build(condition["name"], system, tasks, rate), {"mean_rate_mbps": float(rate.mean() / 1e6), "outage_s": outage}


def execute(plan, assignment: np.ndarray, real) -> tuple[np.ndarray, int]:
    """Carry out, on the real link, a plan that was made without knowing it.

    Tasks keep the planned destination and are served in planned start order.  Each one
    starts at the first slot, not earlier than planned, from which the real upload and
    processing fit the capacity left by the tasks served before it.  A task that can no
    longer finish at its destination inside the horizon runs onboard from its planned
    start.  The last rule assumes that the controller recognises such a task at once,
    which favours the plans made without the link.
    """
    load = np.zeros(len(real.cap), dtype=np.int64)
    out = np.full(real.n_tasks, -1, dtype=np.int64)
    moved = 0
    for i in sorted(range(real.n_tasks), key=lambda i: (plan.slot[assignment[i]], plan.release[i], i)):
        own = np.arange(real.opt_ptr[i], real.opt_ptr[i + 1])
        want, start = plan.dest[assignment[i]], plan.slot[assignment[i]]
        first = own[(real.dest[own] == want) & (real.slot[own] >= start)]
        backup = own[(real.kind[own] == LOCAL) & (real.slot[own] >= start)]
        for stage, group in enumerate((first, backup, own)):
            for o in group[np.argsort(real.slot[group], kind="stable")]:
                p = slice(real.load_ptr[o], real.load_ptr[o + 1])
                if np.all(load[real.load_cell[p]] + real.load_amt[p] <= real.cap[real.load_cell[p]]):
                    out[i] = o
                    break
            if out[i] >= 0:
                moved += stage > 0
                break
        if out[i] < 0:
            out[i] = (backup if len(backup) else own)[-1]  # nothing fits: counted as a violation by the evaluator
        p = slice(real.load_ptr[out[i]], real.load_ptr[out[i] + 1])
        load[real.load_cell[p]] += real.load_amt[p]
    return out, moved


def worker(job: dict) -> list[dict]:
    condition, solver = job["condition"], phys.solver_of(CFG, job["condition"])
    inst, extra = make(condition, job["seed"])
    if "calibration" in job:
        return phys.calibration_rows(inst, condition["name"], job["seed"], job["calibration"], solver)
    tuned = phys.settings("E07", condition["name"])
    scale = tuned["penalty_scale"]
    base = {"condition": condition["name"], "window": condition["window"], "link": condition["link"], "load": condition["tasks"]["tasks"], "information": "full horizon", **extra}
    rows = phys.solve(inst, base, job["seed"], solver, tuned)
    if condition["link"] == "constant_mean":
        # Information control: the plan knows only the mean rate; it is carried out on the measured link.
        real, real_extra = make(condition, job["seed"], "measured")
        exact = phys.exact_optimum(real, solver["milp_time_limit_s"])
        for row in list(rows):
            executed, moved = execute(inst, np.asarray(row["assignment"]), real)
            rows.append({**base, **real_extra, "condition": condition["name"].replace("constant_mean", "executed"), "link": "measured", "information": "mean rate only",
                         "seed": job["seed"], "tasks": real.n_tasks, "digest": wl.digest(real), **tuned, "plan_status": row["milp_status"], "method": row["method"], "milp_status": exact["status"], "milp_cost": exact["cost"],
                         "milp_bound": exact["bound"], "planned_cost": row["cost"], "planned_feasible": row["feasible"], "moved_onboard": moved, **evaluate(real, executed, BASE_PENALTY * scale)})
    return rows


if __name__ == "__main__":
    phys.main("E07", CFG["conditions"], make, worker)
