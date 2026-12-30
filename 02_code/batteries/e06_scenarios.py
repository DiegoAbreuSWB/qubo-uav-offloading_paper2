"""E06 -- large tasks and several access points, close to the setting of UTPTR, with values assumed in this study; E06B -- heterogeneous tasks and servers.

Usage: python -m batteries.e06_scenarios E06  [--calibrate | --ratio]
       python -m batteries.e06_scenarios E06B [--calibrate | --ratio]
"""

from __future__ import annotations

import sys

from batteries import phys
from uavsched.runner import load_config


def make(condition: dict, seed: int):
    return phys.los_instance(load_config(condition["battery"]), condition, seed)


def worker(job: dict) -> list[dict]:
    condition = job["condition"]
    cfg = load_config(condition["battery"])
    inst, extra = make(condition, job["seed"])
    if "calibration" in job:
        return phys.calibration_rows(inst, condition["name"], job["seed"], job["calibration"], phys.solver_of(cfg, condition))
    base = {"condition": condition["name"], "group": condition["group"], **condition.get("factors", {}), **extra}
    return phys.solve(inst, base, job["seed"], phys.solver_of(cfg, condition), phys.settings(condition["battery"], condition["name"]))


if __name__ == "__main__":
    battery = sys.argv.pop(1)
    phys.main(battery, [{**c, "battery": battery} for c in load_config(battery)["conditions"]], make, worker)
