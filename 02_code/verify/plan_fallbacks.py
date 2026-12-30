"""Which rule places each task when a plan made for another link is carried out (`batteries.e07_flypaw.execute`).

Rules, tried in this order for each task, in the order of the planned starts:
  0  planned destination, first slot not earlier than planned that has room for upload and processing
  1  onboard, first free slot not earlier than planned
  2  any destination and any start slot after the release, earliest first (it may start before the planned slot)
  3  nothing fits: the last onboard option, counted as a violation of capacity
Rule 2 uses the link of the whole window.  This program counts how often each rule acted and what the means of the
article would be without the plans that rule 2 made feasible.  E07 stores its plans.  E08 does not, so the plans whose
execution moved a task or violated a limit are made again (deterministic) and must give the recorded counts.  In all
other E08 plans no fallback acted, because the number of moved tasks is recorded.

Usage: python -m verify.plan_fallbacks [--workers 5]   -> 06_analysis/plan_fallbacks.json
"""

from __future__ import annotations

import argparse
import collections
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from batteries import e07_flypaw as e07
from batteries import e08_ericsson as e08
from batteries import phys
from uavsched import kernel
from uavsched import solvers as sv
from uavsched.instance import LOCAL
from uavsched.runner import ROOT, load_rows, normal_scheduling


def rules_used(plan, assignment: np.ndarray, real) -> dict:
    """Repeats `execute` and records the rule of every task; the schedule must be the same."""
    load, out, rule, earlier, elsewhere = np.zeros(len(real.cap), dtype=np.int64), np.full(real.n_tasks, -1), [], 0, 0
    for i in sorted(range(real.n_tasks), key=lambda i: (plan.slot[assignment[i]], plan.release[i], i)):
        own = np.arange(real.opt_ptr[i], real.opt_ptr[i + 1])
        want, start = plan.dest[assignment[i]], plan.slot[assignment[i]]
        onboard = own[(real.kind[own] == LOCAL) & (real.slot[own] >= start)]
        used = 3
        for r, group in enumerate((own[(real.dest[own] == want) & (real.slot[own] >= start)], onboard, own)):
            fits = [o for o in group[np.argsort(real.slot[group], kind="stable")]
                    if all(load[real.load_cell[p]] + real.load_amt[p] <= real.cap[real.load_cell[p]] for p in range(real.load_ptr[o], real.load_ptr[o + 1]))]
            if fits:
                out[i], used = fits[0], r
                break
        if used == 3:
            out[i] = (onboard if len(onboard) else own)[-1]
        if used == 2:
            earlier += int(real.slot[out[i]] < start)
            elsewhere += int(real.dest[out[i]] != want and real.kind[out[i]] != LOCAL)
        rule.append(used)
        p = slice(real.load_ptr[out[i]], real.load_ptr[out[i] + 1])
        load[real.load_cell[p]] += real.load_amt[p]
    executed, moved = e07.execute(plan, assignment, real)
    assert np.array_equal(executed, out) and moved == rule.count(1) + rule.count(2)
    return {"rules": [rule.count(r) for r in range(4)], "earlier": earlier, "elsewhere": elsewhere}


def job_e07(job) -> list[dict]:
    name, seed, plans = job
    condition = next(c for c in e07.CFG["conditions"] if c["name"] == name)
    plan, real = e07.make(condition, seed)[0], e07.make(condition, seed, "measured")[0]
    return [{"condition": name, "seed": seed, "method": m, **rules_used(plan, np.asarray(a, dtype=int), real)} for m, a in plans]


def job_e08(job) -> list[dict]:
    name, known, seed, recorded = job
    condition = next(c for c in e08.CFG["conditions"] if c["name"] == name)
    plan, real = e08.make(condition, seed, known)[0], e08.make(condition, seed)[0]
    solver, tuned = phys.solver_of(e08.CFG, condition), phys.settings("E08", name)
    plans = {}
    if "MILP" in recorded:
        plans["MILP"] = phys.exact_optimum(plan, solver["milp_time_limit_s"])["assignment"]
    if set(recorded) - {"MILP"}:
        plans |= {m: r["assignment"] for m, r in sv.solve_all(plan, seed, solver["proposals_per_task"] * plan.n_tasks, solver["restarts"], tuned["penalty_scale"], t_start=tuned["t_start"],
                                                              full_eval=False, same_time_ratio=tuned["same_time_ratio"], draws=kernel.REJECTION).items()}
    out = []
    for m, moved in recorded.items():
        if plans[m] is None:  # the exact plan was not found again within the time limit; the recorded count is kept
            out.append({"condition": f"{name}-{known.replace(' ', '_')}", "seed": seed, "method": m, "rules": None, "moved": moved})
            continue
        r = rules_used(plan, np.asarray(plans[m], dtype=int), real)
        assert r["rules"][1] + r["rules"][2] == moved, (job, m)
        out.append({"condition": f"{name}-{known.replace(' ', '_')}", "seed": seed, "method": m, **r})
    return out


def summary(found: list[dict], plans: int, tasks: int) -> dict:
    unknown = [f for f in found if f["rules"] is None]
    found = [f for f in found if f["rules"] is not None]
    third = [f for f in found if f["rules"][2]]
    counts = np.sum([f["rules"] for f in found], axis=0) if found else np.zeros(4, int)
    return {"exact plans not found again (moved tasks, rule unknown)": {f"{f['condition']} seed {f['seed']}": f["moved"] for f in unknown}, "plans executed": plans, "tasks placed": tasks, "tasks moved onboard after the planned start (rule 1)": int(counts[1]), "tasks placed by rule 2": int(counts[2]), "tasks without room (rule 3)": int(counts[3]),
            "plans with rule 2": len(third), "of these feasible": sum(f["rules"][3] == 0 for f in third), "plans with rule 3": sum(f["rules"][3] > 0 for f in found),
            "rule 2: tasks started before the planned slot": sum(f["earlier"] for f in third), "rule 2: tasks sent to another offloading destination": sum(f["elsewhere"] for f in third),
            "plans with rule 2 by condition": dict(collections.Counter(f["condition"] for f in third)),
            "feasible plans with rule 2": [f"{f['condition']} seed {f['seed']} {f['method']}" for f in third if f["rules"][3] == 0]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    a = load_rows("E07")
    a = a[(a.link == "constant_mean") & a.assignment.notna()]
    jobs7 = [(n, int(s), list(zip(g.method, g.assignment))) for (n, s), g in a.groupby(["condition", "seed"])]
    b = load_rows("E08")
    b = b[b.moved_onboard.notna()]
    touched = b[(b.moved_onboard > 0) | ~b.feasible.astype(bool)]
    exact = touched.method == "MILP"
    jobs8 = [(c[: -len(i) - 1], i, int(s), dict(zip(g.method, g.moved_onboard.astype(int)))) for x in (touched[exact], touched[~exact]) for (c, i, s), g in x.groupby(["condition", "information", "seed"])]
    with ProcessPoolExecutor(args.workers, initializer=normal_scheduling) as pool:
        found8 = []
        for job, rows in zip(jobs8, pool.map(job_e08, jobs8)):
            print(job[:3], [(r["method"], r["rules"]) for r in rows], flush=True)
            found8 += rows
        found7 = [r for rows in pool.map(job_e07, jobs7, chunksize=8) for r in rows]
    out = {"E07": summary(found7, len(a), int(a.tasks.sum())), "E08": summary(found8, len(b), int(b.tasks.sum()))}
    drop = {(f["condition"], f["seed"], f["method"]) for f in found8 if f["rules"] and f["rules"][2]}
    ok = b[b.feasible.astype(bool)].assign(gap=lambda r: 100 * (r.cost / r.milp_cost - 1))
    kept = ok[[k not in drop for k in zip(ok.condition, ok.seed, ok.method)]]
    mean, without = (x.groupby(["condition", "method"]).gap.mean() for x in (ok, kept))
    out["E08"]["mean gap (%) that changes when the plans with rule 2 are left out"] = {" ".join(k): [round(mean[k], 1), round(without[k], 1)] for k in mean.index if abs(mean[k] - without[k]) > 1e-9}
    (ROOT / "06_analysis" / "plan_fallbacks.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
