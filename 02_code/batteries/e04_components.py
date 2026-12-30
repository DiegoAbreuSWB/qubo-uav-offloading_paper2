"""E04 -- physical cost components and an active communication constraint.

Usage: python -m batteries.e04_components --calibrate      # temperature and penalty scale, calibration seeds only
       python -m batteries.e04_components --ratio          # time per proposal of QFA over SA, machine otherwise idle
       python -m batteries.e04_components                  # evaluation
       python -m batteries.e04_components --sweep          # penalty sweep with active bandwidth (E02)
"""

from __future__ import annotations

import sys

from batteries import phys
from uavsched import kernel
from uavsched import solvers as sv
from uavsched.instance import BASE_PENALTY, evaluate
from uavsched.runner import load_config, run_jobs

CFG = load_config("E04")


def make(condition: dict, seed: int):
    return phys.los_instance(CFG, condition, seed)


def worker(job: dict) -> list[dict]:
    condition = job["condition"]
    inst, extra = make(condition, job["seed"])
    if "calibration" in job:
        return phys.calibration_rows(inst, condition["name"], job["seed"], job["calibration"], phys.solver_of(CFG, condition))
    if "sweep" in job:
        exact = phys.exact_optimum(inst, CFG["solver"]["milp_time_limit_s"])
        rows = []
        for s in job["sweep"]:
            for m, r in sv.solve_all(inst, job["seed"], CFG["solver"]["proposals_per_task"] * inst.n_tasks, CFG["solver"]["restarts"], s, methods=("SA", "QFA"),
                                     t_start=phys.settings("E04", condition["name"])["t_start"], full_eval=False, draws=kernel.REJECTION).items():
                r.pop("assignment")
                rows.append({"scenario": condition["name"], "seed": job["seed"], "scale": s, "method": m, "milp_status": exact["status"], "milp_cost": exact["cost"], "milp_bound": exact["bound"], **r})
        return rows
    base = {"condition": condition["name"], "group": condition["group"], "uplink_units": inst.meta["uplink_units"], "order": {**CFG["tasks"], **condition.get("tasks", {})}["order"], "dt_s": inst.meta["dt"], **extra}
    rows = phys.solve(inst, base, job["seed"], phys.solver_of(CFG, condition), phys.settings("E04", condition["name"]))
    if condition.get("group") == "bandwidth":
        # Does the schedule that ignores the uplink violate it?  Same tasks and link, uplink not limiting.
        free, _ = make({**condition, "system": {**condition.get("system", {}), "uplink_units": CFG["uplink_ample"]}}, job["seed"])
        relaxed = phys.exact_optimum(free, CFG["solver"]["milp_time_limit_s"])
        if relaxed["assignment"] is not None:  # option lists are identical, so the assignment can be re-evaluated under the limited uplink
            rows.append({**{k: v for k, v in rows[0].items() if k in ("condition", "group", "uplink_units", "order", "dt_s", "seed", "tasks", "digest", "milp_status", "milp_cost")},
                         "method": "MILP_ignoring_uplink", "relaxed_status": relaxed["status"], **evaluate(inst, relaxed["assignment"], BASE_PENALTY)})
    return rows


if __name__ == "__main__":
    if "--sweep" in sys.argv:
        sweep = CFG["penalty_sweep"]
        chosen = [c for c in CFG["conditions"] if c["name"] in sweep["conditions"]]
        jobs = [{"job": f"{c['name']}/{k}", "condition": c, "seed": CFG["seed_base"] + k, "sweep": sweep["scales"]} for c in chosen for k in range(sweep["seeds"])]
        run_jobs("E02_physical", jobs, worker, workers=7, config=CFG)
    else:
        phys.main("E04", CFG["conditions"], make, worker)
