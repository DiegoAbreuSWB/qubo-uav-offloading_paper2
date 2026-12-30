"""Equal-time comparison of the two proposal rules (E01_time).

Unit: the instance (mean cost of its feasible chains).  Holm over the scenarios, for each time budget.

Usage: python -m analysis.e01_time
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.tex import NAMES, num, table
from uavsched import stats
from uavsched.runner import ROOT, load_rows

DRAWS = ("het_small", "het_medium", "het_high", "nonadv_small", "nonadv_medium", "uniform_small", "uniform_medium", "mixed_small", "mixed_medium")


def main() -> None:
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
    r = load_rows("E01_time")
    speed = r[r.kind == "calibration"].pivot_table(index="scenario", columns="policy", values="ns_per_proposal", aggfunc="median")
    print("nanoseconds per proposal\n", speed.assign(ratio=speed.QFA / speed.SA).round(2).to_string())
    runs = r[r.kind == "run"].copy()
    runs["ok"] = [np.array(f, dtype=bool) for f in runs.feasible]
    runs["cost"] = [float(np.mean(np.array(c)[ok])) if ok.any() else np.nan for c, ok in zip(runs.costs, runs.ok)]
    runs["feasible_share"] = [ok.mean() for ok in runs.ok]
    runs["elapsed"] = [float(np.median(e)) for e in runs.elapsed_ms]
    runs["gap"] = 100 * (runs.cost - runs.optimum) / runs.optimum
    achieved = runs.pivot_table(index=["scenario", "k", "budget_ms"], columns="policy", values="elapsed")
    achieved["ratio"] = achieved.QFA / achieved.SA
    print("achieved time of QFA over SA, by budget\n", achieved.groupby("budget_ms").ratio.describe(percentiles=[0.05, 0.5, 0.95]).round(3).to_string())
    print("\n", achieved.groupby("scenario").ratio.median().round(3).to_string())
    runs["method"], runs["seed"] = runs.policy, runs.k
    c = stats.compare(runs.assign(feasible=runs.cost.notna()), [("QFA", "SA")], ["budget_ms", "scenario"], family=["budget_ms"])
    c.to_csv(ROOT / "06_analysis" / "E01_time_paired.csv", index=False)
    gap = runs.groupby(["budget_ms", "scenario", "policy"]).agg(gap=("gap", "mean"), share=("feasible_share", "mean"), iterations=("iterations", "median")).unstack()
    print(gap.round(2).to_string())
    print(c[["budget_ms", "scenario", "n", "gain_pct", "mean_diff", "ci_low", "ci_high", "wins", "losses", "p_holm", "rank_biserial", "mean_agrees"]].round(3).to_string(index=False))
    body = []
    for title, member in (("One task set per scenario", lambda s: s not in DRAWS), ("A different task set for every seed", lambda s: s in DRAWS)):
        chosen = [s for s in runs.scenario.unique() if member(s)]
        body.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{title} ({', '.join(NAMES.get(s, {'uniform_medium': 'UNIFORM-M', 'mixed_small': 'MIXED-S'}.get(s, s)) for s in chosen)})}}}} \\")
        for budget in sorted(runs.budget_ms.unique()):
            g, t = gap.loc[budget].loc[chosen], c[(c.budget_ms == budget) & c.scenario.isin(chosen)]
            better, worse = int(((t.p_holm < 0.05) & (t.rank_biserial < 0)).sum()), int(((t.p_holm < 0.05) & (t.rank_biserial > 0)).sum())
            body.append(" & ".join([f"{budget:g}", num(g[("gap", "SA")].median(), 2), num(g[("gap", "QFA")].median(), 2), str(better), str(worse), str(len(t) - better - worse), num(g[("iterations", "SA")].div(g[("iterations", "QFA")]).median(), 1)]) + r" \\")
    table("tab_equal_time",
          "Comparison of the proposal rules with approximately equal run time (start: best greedy schedule, 50 seeds per scenario, 10 chains per seed, one process, incremental scoring for both). Median over the scenarios of the mean gap to the certified optimum, and number of scenarios in which the paired signed-rank test favors each rule (Holm-corrected over the eight scenarios for each run time) or neither (n.s.). The last column is the ratio of the proposals that SA and QFA complete. The first column is the target; Table~\\ref{tab:achieved-times} gives the run times reached.",
          "tab:equal-time", "rrrrrrr", [r"Run time (ms) & SA gap (\%) & QFA gap (\%) & QFA better & SA better & n.s. & Proposals SA/QFA \\"], body, sep=4)


if __name__ == "__main__":
    main()
