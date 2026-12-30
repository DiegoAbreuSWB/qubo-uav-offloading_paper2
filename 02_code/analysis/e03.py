"""E03 analysis: scalability with controlled pressure.

Two questions are kept apart: how much a global plan can gain over greedy rules
(certified optimum versus greedy) and how much of it the annealers reach with a
fixed number of proposals per task.

Seeds: in the ``core`` and ``published_rule`` groups all seeds of a configuration
describe one task set and only change the task order and the chains; in the ``order``
and ``heterogeneous`` groups every seed is a new draw.

Holm families: configurations of the same group, for each pair of methods.  This
family was written down after the first rows existed (E03.json, "statistics"), so the
number of significant cells is also printed for the other plausible choices.

Usage: python -m analysis.e03
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from uavsched import stats
from uavsched.runner import ROOT, RUNS, load_config, load_rows

OUT = ROOT / "06_analysis"
CFG = load_config("E03")
KEYS = ["group", "workload", "order", "policy", "target_pressure", "tasks", "config"]


def rows() -> pd.DataFrame:
    parts = [load_rows(b) for b in ("E03", "E03_large") if (RUNS / b / "jobs.jsonl").exists()]
    r = pd.concat(parts, ignore_index=True)
    r["base_method"] = r.method
    tag = r.start.notna()
    r.loc[tag, "method"] = r.method[tag] + "|" + r.start[tag].astype(str) + "|" + r.budget[tag].map(lambda b: "" if pd.isna(b) else str(int(b)))
    greedy = r[r.base_method.isin(["Arrival", "Cost", "EDF", "Priority"])].copy()
    greedy["best_greedy"] = greedy.method
    greedy["rank"] = np.where(greedy.feasible.astype(bool), 0, 1)  # feasible schedules first, then the cheapest
    best = greedy.sort_values(["rank", "cost"], kind="stable").groupby(["config", "seed"], sort=False).head(1).drop(columns="rank").assign(method="BestGreedy", base_method="BestGreedy")
    r = pd.concat([r, best], ignore_index=True)
    r["target_pressure"] = r.target_pressure.fillna(-1)
    return r


def describe(r: pd.DataFrame) -> pd.DataFrame:
    out = []
    for key, cell in r.groupby(KEYS, sort=False):
        one = cell.drop_duplicates("seed")
        row = dict(zip(KEYS, key), seeds=len(one), edge_pressure=one.edge_pressure.mean(), peak1=one.pressure_peak1_edge.mean(), peak2=one.pressure_peak2_edge.mean(), peak4=one.pressure_peak4_edge.mean(),
                   certified=int((one.milp_status == "optimal").sum()), max_milp_gap_pct=100 * one.milp_gap.max(), milp_median_s=one.milp_s.median())
        for m, g in cell.groupby("method", sort=False):
            row[f"feasible|{m}"] = 100 * g.feasible.mean()
            g = g[g.feasible.astype(bool)]  # an infeasible schedule has no valid cost or service level
            certified = g[g.milp_status == "optimal"]
            valid = certified if m == "MILP" else g
            row[f"cost|{m}"], row[f"sd|{m}"], row[f"averaged|{m}"] = valid.cost.mean(), valid.cost.std(ddof=1), len(valid)
            row[f"in_gap|{m}"] = len(certified)
            row[f"gap|{m}"] = (100 * (certified.cost - certified.milp_cost) / certified.milp_cost).mean() if len(certified) else np.nan
            row[f"critical_deadline|{m}"], row[f"ordinary_deadline|{m}"] = 100 * g.deadline_critical.mean(), 100 * g.deadline_noncritical.mean()
            row[f"edge_use|{m}"] = 100 * g.util_edge.mean()
        out.append(row)
    return pd.DataFrame(out)


def cannot_lose(cell: dict, method: str, reference: str) -> bool:
    """The method starts from the reference (or from a schedule at least as good), or is a certified optimum."""
    if method == "MILP":
        return True
    start = method.split("|")[1]
    return reference == "Arrival" or (reference == "BestGreedy" and start == "best")


def main() -> None:
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 300)
    r = rows()
    d = describe(r)
    d.to_csv(OUT / "E03_summary.csv", index=False)
    pairs = [("MILP", "Arrival"), ("MILP", "BestGreedy")]
    for budget in CFG["proposals_per_task"]:
        for start in CFG["starts"]:
            q, s = f"QFA|{start}|{budget}", f"SA|{start}|{budget}"
            pairs += [(q, "Arrival"), (q, "BestGreedy"), (q, s), (s, "Arrival")]
    usable = r[(r.method != "MILP") | (r.milp_status == "optimal")]  # an incumbent at the time limit is not an optimum
    c = stats.compare(usable, pairs, KEYS, constructed=cannot_lose, family=["group", "method", "reference"])
    tested = c[c.p_raw.notna()]
    for name, family in {"declared: group": ["group", "method", "reference"], "all configurations": ["method", "reference"], "group and pressure": ["group", "target_pressure", "method", "reference"], "one family": ["planned"]}.items():
        q = tested.assign(one=0, h=np.nan)
        for _, index in q.groupby(["one"] if name == "one family" else family).groups.items():
            q.loc[index, "h"] = stats.holm(q.loc[index, "p_raw"])
        print(f"significant cells, Holm over {name}:", {f"{m} vs {x}": f"{int(((g.h < 0.05) & (g.rank_biserial < 0)).sum())} better, {int(((g.h < 0.05) & (g.rank_biserial > 0)).sum())} worse of {len(g)}" for (m, x), g in q.groupby(["method", "reference"], sort=False) if "1000" in m})
    c.to_csv(OUT / "E03_paired.csv", index=False)
    show = ["workload", "order", "policy", "target_pressure", "tasks", "seeds", "edge_pressure", "peak2", "certified", "gap|Arrival", "gap|BestGreedy", "gap|SA|best|100", "gap|QFA|best|100", "gap|SA|best|1000", "gap|QFA|best|1000", "gap|QFA|Arrival|100", "gap|QFA|Arrival|1000"]
    print(d.sort_values(["group", "workload", "order", "policy", "target_pressure", "tasks"])[show].round(2).to_string(index=False))
    feas = d[[k for k in d if k.startswith("feasible|")]].min()
    print("lowest feasible share (%)", feas.round(1).to_dict())


if __name__ == "__main__":
    main()
