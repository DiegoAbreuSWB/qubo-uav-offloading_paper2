"""E01 analysis: effect of the proposal policy alone (QFA minus SA).

Paired unit: the generator seed (50 per scenario).  Each value is the mean over 20
chains.  In the heterogeneous and non-adversarial scenarios every seed is a different
task set.  In the main and overload scenarios all seeds describe one task set (they
change the task order, the priorities of critical tasks and the chains, see
``verify.distinct_instances``), so those rows compare the policies on one workload.
A chain that ends infeasible has no valid original cost; costs are compared only
between seeds whose 40 chains are all feasible and the rest is counted.

Holm families: the 13 scenarios of E01, and the 6 of E01_draws, for each budget and
start.  The direction of a significant difference is the sign of the rank-biserial
effect, which is what the signed-rank test evaluates.

Usage: python -m analysis.e01
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from uavsched import stats
from uavsched.runner import ROOT, load_config, load_rows

OUT = ROOT / "06_analysis"
CFG = load_config("E01")


SETS = {name: load_config(name)["scenarios"] for name in ("E01", "E01_draws")}


def table() -> pd.DataFrame:
    rows = pd.concat([load_rows(name).assign(set=name) for name in SETS], ignore_index=True)
    rows["cost"] = rows.costs.map(np.mean)
    rows["feasible_share"] = rows.feasible.map(np.mean)
    rows["best_chain"] = rows.costs.map(np.min)
    rows["gap_pct"] = 100 * (rows.cost - rows.optimum) / rows.optimum
    rows["hit_share"] = [np.mean(np.abs(np.array(c) - o) < 1e-6) for c, o in zip(rows.costs, rows.optimum)]
    rows["infeasible_proposal_pct"] = 100 * rows.infeasible_proposals / rows.proposals
    rows["accepted_pct"] = 100 * rows.accepted / rows.proposals
    rows["accepted_infeasible_pct"] = 100 * rows.accepted_infeasible / rows.proposals
    rows["fallback_pct"] = 100 * rows.fallbacks / rows.proposals
    return rows


def effects(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    order = {s: i for i, s in enumerate(sum(SETS.values(), []))}
    for (group, start, budget, scenario), cell in rows.groupby(["set", "start", "budget", "scenario"], sort=False):
        a = cell[cell.policy == "QFA"].set_index("k").sort_index()
        b = cell[cell.policy == "SA"].set_index("k").sort_index()
        assert a.index.equals(b.index) and len(a) == CFG["instances_per_scenario"]
        ok = (a.feasible_share == 1) & (b.feasible_share == 1)
        row = {"set": group, "start": start, "budget": budget, "scenario": scenario, "instances": len(a), "compared": int(ok.sum()),
               "feasible_pct_SA": 100 * b.feasible_share.mean(), "feasible_pct_QFA": 100 * a.feasible_share.mean(),
               "gap_SA": b.gap_pct[ok].mean(), "gap_QFA": a.gap_pct[ok].mean(), "hit_SA": 100 * b.hit_share.mean(), "hit_QFA": 100 * a.hit_share.mean(),
               "chain_sd_SA": b.costs[ok].map(lambda c: np.std(c, ddof=1)).mean() if ok.any() else np.nan, "chain_sd_QFA": a.costs[ok].map(lambda c: np.std(c, ddof=1)).mean() if ok.any() else np.nan}
        for name in ("infeasible_proposal_pct", "accepted_pct", "accepted_infeasible_pct", "fallback_pct"):
            row[f"{name}_SA"], row[f"{name}_QFA"] = b[name].mean(), a[name].mean()
        for policy, c in (("SA", b), ("QFA", a)):  # capacity units exceeded by an infeasible proposal: ratio of totals, empty if there is none
            total = c.infeasible_proposals.sum()
            row[f"units_per_infeasible_proposal_{policy}"] = c.infeasible_units.sum() / total if total else np.nan
        if ok.any():
            p = stats.paired(a.cost[ok], b.cost[ok])
            row.update({k: p[k] for k in ("mean_method", "mean_reference", "mean_diff", "ci_low", "ci_high", "nonzero", "wins", "losses", "p_raw", "rank_biserial")})
            row["diff_pct_of_optimum"] = 100 * ((a.cost[ok] - b.cost[ok]) / a.optimum[ok]).mean()
        out.append(row)
    res = pd.DataFrame(out)
    res["p_holm"] = np.nan
    for _, index in res.groupby(["set", "start", "budget"], sort=False).groups.items():
        res.loc[index, "p_holm"] = stats.holm(res.loc[index, "p_raw"].fillna(1.0))
    res["better"] = np.where(res.p_holm >= 0.05, "n.s.", np.where(res.rank_biserial < 0, "QFA", "SA"))
    res["mean_agrees"] = (np.sign(res.mean_diff) == np.sign(res.rank_biserial)) & ((res.ci_low > 0) | (res.ci_high < 0))
    res["order"] = res.scenario.map(order)
    return res.sort_values(["set", "start", "budget", "order"], key=lambda c: c.map(lambda v: (0, 0) if v == "published" else (1, int(v))) if c.name == "budget" else c).drop(columns="order").reset_index(drop=True)


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 40)
    rows = table()
    res = effects(rows)
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "E01_policy_effect.csv", index=False)
    primary = res[(res.start == "best") & (res.budget == "published")]
    print("PRIMARY (published budget, best-greedy start)")
    print(primary[["set", "scenario", "compared", "feasible_pct_SA", "feasible_pct_QFA", "gap_SA", "gap_QFA", "mean_diff", "ci_low", "ci_high", "wins", "losses", "p_holm", "rank_biserial", "infeasible_proposal_pct_SA", "infeasible_proposal_pct_QFA", "accepted_pct_SA", "accepted_pct_QFA"]].round(3).to_string(index=False))
    kind = {**{s: "main" for s in SETS["E01"][:7]}, **{s: "heterogeneous" for s in SETS["E01"][7:10]}, **{s: "overload" for s in SETS["E01"][10:]}, **{s: "non-adversarial" for s in SETS["E01_draws"]}}
    res["kind"] = res.scenario.map(kind)
    print(res.groupby(["kind", "start", "budget"], sort=False).apply(lambda d: pd.Series({"QFA better": int((d.better == "QFA").sum()), "SA better": int((d.better == "SA").sum()), "n.s.": int((d.better == "n.s.").sum()),
          "median gap SA": d.gap_SA.median(), "median gap QFA": d.gap_QFA.median(), "min compared": int(d.compared.min())}), include_groups=False).round(2).to_string())
    print("significant, but the mean or its interval does not agree:", res[(res.better != "n.s.") & ~res.mean_agrees][["scenario", "start", "budget", "mean_diff", "ci_low", "ci_high", "rank_biserial", "p_holm"]].round(3).to_string(index=False))
