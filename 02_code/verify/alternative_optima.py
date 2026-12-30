"""How much can the components differ between schedules of equal, optimal cost?

When the latency and waiting weights are zero, many start slots and the choice between edge and cloud cost the same,
so the schedule that the MILP returns is one of several optima.  For each instance of these conditions of E04 the
program keeps the total cost at the optimum and solves four further MILPs: smallest and largest total waiting time,
and smallest and largest number of cloud tasks.  ``--all`` does it for every condition of the component study.

Usage: python -m verify.alternative_optima [--all] [--workers 8]      -> 06_analysis/E04_alternative_optima.csv
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack

from batteries import e04_components as e04
from uavsched import solvers as sv
from uavsched.instance import CLOUD, evaluate
from uavsched.runner import ROOT, load_rows, normal_scheduling

LIMIT_S = 120.0
TOLERANCE = 1e-7  # relative cost difference accepted as equal


def ranges(job: tuple[dict, int, float]) -> dict:
    condition, seed, optimum = job
    inst, _ = e04.make(condition, seed)
    room = optimum * (1 + TOLERANCE)
    columns = sv.affordable(inst, np.arange(inst.n_options), room)
    matrix, lower, upper, task_of = sv.constraint_matrix(inst, columns)
    rows = vstack([matrix, csr_matrix(inst.obj[columns][None, :])]).tocsr()
    limits = LinearConstraint(rows, np.append(lower, -np.inf), np.append(upper, room))
    n = inst.n_tasks
    out = {"condition": condition["name"], "seed": seed, "tasks": n, "optimum": optimum}
    for name, value in (("wait_s", inst.components["wait_s"][columns]), ("cloud_tasks", (inst.kind[columns] == CLOUD).astype(float))):
        for side, sign in (("min", 1.0), ("max", -1.0)):
            r = milp(sign * value, integrality=np.ones(len(columns)), bounds=Bounds(0.0, 1.0), constraints=limits, options={"time_limit": LIMIT_S, "mip_rel_gap": 0.0})
            pick = np.flatnonzero(r.x > 0.5) if r.x is not None else np.array([], dtype=int)
            a = np.full(n, -1, dtype=np.int64)
            a[task_of[pick]] = columns[pick]
            check = evaluate(inst, a) if len(pick) == n and (a >= 0).all() else {"feasible": False, "cost": np.inf}
            valid = bool(check["feasible"]) and check["cost"] <= optimum * (1 + 1e-6)
            out[f"{name}_{side}"] = float(value[pick].sum()) if valid else np.nan
            out[f"{name}_{side}_status"] = "optimal" if r.status == 0 and valid else "not certified"
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    recorded = load_rows("E04")
    recorded = recorded[(recorded.method == "MILP") & (recorded.milp_status == "optimal")]
    wanted = [c for c in e04.CFG["conditions"] if c["group"] == "weights" and (args.all or "no_latency" in c["name"])]
    if not wanted:
        raise SystemExit("no such condition")
    jobs = [(c, int(r.seed), float(r.cost)) for c in wanted for r in recorded[recorded.condition == c["name"]].itertuples()]
    with ProcessPoolExecutor(args.workers, initializer=normal_scheduling) as pool:
        d = pd.DataFrame(pool.map(ranges, jobs, chunksize=2))
    kept = recorded.set_index(["condition", "seed"])
    d["wait_s_reported"] = [kept.loc[(c, s), "c_wait_s"] for c, s in zip(d.condition, d.seed)]
    d["cloud_tasks_reported"] = [kept.loc[(c, s), "n_cloud"] for c, s in zip(d.condition, d.seed)]
    d.to_csv(ROOT / "06_analysis" / "E04_alternative_optima.csv", index=False)
    status = [k for k in d if k.endswith("_status")]
    print("certified ranges:", int((d[status] == "optimal").all(axis=1).sum()), "of", len(d))
    g = d.groupby("condition")
    per_task = pd.DataFrame({f"mean wait {k} (s)": g[f"wait_s_{k}"].sum() / g.tasks.sum() for k in ("min", "reported", "max")} | {f"cloud {k} (%)": 100 * g[f"cloud_tasks_{k}"].sum() / g.tasks.sum() for k in ("min", "reported", "max")})
    print(per_task.round(2).to_string())


if __name__ == "__main__":
    main()
