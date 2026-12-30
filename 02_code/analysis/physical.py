"""Analysis shared by the physical batteries (E04, E06, E06B, E07, E09).

The tested comparisons are QFA against SA with the same number of proposals and with the
same run time (SA_time).  Against the best greedy schedule, which is the start of both
annealers, they cannot lose, and neither can a certified optimum: those pairs are
described by the mean difference and the share of improved instances.
Exception: plans made with the mean rate and executed on the measured link (E07) can be
worse than any other plan, so all their comparisons are tests.  The Holm family of each
battery is written in its configuration ("statistics").

Usage: python -m analysis.physical E04 [E06 ...]
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from uavsched import stats
from uavsched.runner import ROOT, load_config, load_rows

OUT = ROOT / "06_analysis"
METHODS = ["Arrival", "Cost", "EDF", "Priority", "Local", "SA", "SA_time", "QFA", "MILP"]
COMPONENTS = ["c_latency_s", "c_wait_s", "c_upload_s", "c_process_s", "c_uav_j", "c_tx_j", "c_local_j", "c_edge_j", "c_comm_s", "c_airtime_s", "c_backhaul_s", "c_rounding_s", "c_late_s", "c_weighted_late_s"]
METRICS = ["cost", "deadline_all", "deadline_critical", "deadline_noncritical", "n_local", "n_edge", "n_cloud", "critical_local", "critical_edge", "critical_cloud", "util_edge", "util_local", "util_uplink", "peak_util_uplink", "overflow_uplink", "overflow_edge", "overflow_local"]
TESTED = [("QFA", "SA"), ("QFA", "SA_time")]
COMPARISONS = TESTED + [("QFA", "Arrival"), ("QFA", "BestGreedy"), ("SA", "BestGreedy"), ("SA_time", "BestGreedy"), ("MILP", "BestGreedy"), ("MILP", "QFA")]


def with_best_greedy(rows: pd.DataFrame) -> pd.DataFrame:
    """BestGreedy = cheapest feasible greedy schedule of the instance (cheapest overall if none is feasible).

    For a plan that is executed on another link the rule is chosen by what the planner
    knows, the planned cost and feasibility, never by the outcome.
    """
    g = rows[rows.method.isin(["Arrival", "Cost", "EDF", "Priority"])].copy()
    feasible, cost = g.feasible.astype(bool), g.cost
    if "planned_cost" in g:
        planned = g.planned_cost.notna()
        feasible, cost = feasible.where(~planned, g.planned_feasible.fillna(False).astype(bool)), cost.where(~planned, g.planned_cost)
    best = g.assign(rank=np.where(feasible, 0, 1), key=cost).sort_values(["rank", "key"], kind="stable").groupby(["condition", "seed"], sort=False).head(1).drop(columns=["rank", "key"]).assign(method="BestGreedy")
    return pd.concat([rows, best], ignore_index=True)


def describe(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    out = []
    for key, cell in rows.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        for m, g in cell.groupby("method", sort=False):
            ok = g[g.feasible.astype(bool)]
            cert = ok[ok.milp_status == "optimal"]
            executed = "planned_cost" in g and g.planned_cost.notna().any()
            if m == "MILP" and not executed:
                ok = cert  # an incumbent at the time limit is not the optimum
            row = dict(zip(by, key), method=m, instances=len(g), averaged=len(ok), feasible_pct=100 * g.feasible.astype(bool).mean(), certified=int((g.milp_status == "optimal").sum()),
                       cost_sd=ok.cost.std(ddof=1), gap_pct=(100 * (cert.cost - cert.milp_cost) / cert.milp_cost).mean() if len(cert) else np.nan)
            row.update({k: ok[k].mean() for k in METRICS + [c for c in COMPONENTS if c in g] if k in g})
            if "runtime_s" in g:
                row["runtime_s"] = g.runtime_s.mean()
            if executed:
                row.update(plans_certified=int((g.plan_status == "optimal").sum()), planned_feasible_pct=100 * g.planned_feasible.astype(bool).mean(), moved_onboard=g.moved_onboard.mean())
            out.append(row)
    return pd.DataFrame(out)


def compare(rows: pd.DataFrame, by: list[str], family: list[str], comparisons=COMPARISONS) -> pd.DataFrame:
    executed = set(rows[rows.planned_cost.notna()].condition) if "planned_cost" in rows else set()
    keep = (rows.method != "MILP") | (rows.milp_status == "optimal")
    if executed:
        # For an executed plan the status that counts is the one of the plan, and a plan that broke a limit is left out of the pairs.
        carried = rows.condition.isin(executed)
        keep = keep.where(~carried, ((rows.method != "MILP") | (rows.plan_status == "optimal")) & rows.planned_feasible.fillna(False).astype(bool))
        dropped = rows[carried & ~keep].groupby("method").size()
        print("executed plans left out of the pairs (uncertified optimum or infeasible plan):", dropped.to_dict() or "none")
    usable = rows[keep]
    return stats.compare(usable, comparisons, by, family=["method", "reference", *family], constructed=lambda cell, method, reference: (method, reference) not in TESTED and cell["condition"] not in executed)


def main(battery: str) -> None:
    rows = load_rows(battery)
    spec = load_config(battery)["statistics"]
    main_rows = with_best_greedy(rows[rows.method.isin(METHODS)])
    d, c = describe(main_rows, ["condition"]), compare(main_rows, ["condition", *spec["family"]], spec["family"])
    d.to_csv(OUT / f"{battery}_summary.csv", index=False)
    c.to_csv(OUT / f"{battery}_paired.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 400)
    status = rows.drop_duplicates(["condition", "seed"]).groupby("condition", sort=False).milp_status.value_counts().unstack(fill_value=0)
    print(f"== {battery}: MILP status\n{status.to_string()}")
    wide = d.pivot(index="condition", columns="method", values="gap_pct").reindex(rows.condition.drop_duplicates())
    print("gap % to the certified optimum\n" + wide[[m for m in METHODS[:-1] + ["BestGreedy"] if m in wide]].round(2).to_string())
    feas = d.pivot(index="condition", columns="method", values="feasible_pct").reindex(wide.index)
    print("feasible % (only rows below 100)\n" + feas[feas.min(axis=1) < 100].round(1).to_string())
    print(c[["condition", "method", "reference", "n", "gain_pct", "improved_pct", "mean_diff", "ci_low", "ci_high", "wins", "losses", "p_holm", "rank_biserial"]].round(3).to_string(index=False))
    if "plans_certified" in d:
        e = d[d.plans_certified.notna()]
        print("plans carried out on the measured link\n" + e[["condition", "method", "instances", "plans_certified", "planned_feasible_pct", "feasible_pct", "gap_pct", "moved_onboard"]].round(2).to_string(index=False))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        main(name)
