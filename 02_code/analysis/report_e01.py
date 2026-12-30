"""Tables of the proposal ablation (E01 and E01_draws) for the manuscript.

Usage: python -m analysis.report_e01      (after analysis.e01)
"""

import pandas as pd

from analysis.tex import NAMES, ci, num, pval, table
from uavsched.runner import ROOT, load_config

NAMES = {**NAMES, "nonadv_small": "RANDOM-S", "nonadv_medium": "RANDOM-M", "uniform_small": "UNIFORM-S", "uniform_medium": "UNIFORM-M", "mixed_small": "MIXED-S", "mixed_medium": "MIXED-M"}
E01 = load_config("E01")["scenarios"]
SAME, DRAWN = E01[:7] + E01[10:], E01[7:10] + load_config("E01_draws")["scenarios"]
TITLES = [(SAME, "One task set per scenario; the 50 seeds change task order and critical priorities"), (DRAWN, "A different task set for every seed")]

if __name__ == "__main__":
    d = pd.read_csv(ROOT / "06_analysis" / "E01_policy_effect.csv", dtype={"budget": str})
    p = d[(d.start == "best") & (d.budget == "published")].set_index("scenario")
    body = []
    for scenarios, title in TITLES:
        body.append(rf"\multicolumn{{10}}{{l}}{{\textit{{{title}}}}} \\")
        for s in scenarios:
            r = p.loc[s]
            body.append(" & ".join([NAMES[s], num(r.infeasible_proposal_pct_SA, 1), num(r.infeasible_proposal_pct_QFA, 2), num(r.gap_SA), num(r.gap_QFA), num(r.mean_diff),
                                    ci(r.ci_low, r.ci_high), f"{r.wins}/{r.losses}", pval(r.p_holm), num(r.rank_biserial)]) + r" \\")
    table("tab_ablation",
          "Ablation of the proposal rule under the base budget and starting schedule (50 paired seeds per scenario, 20 chains per seed and method, common random seeds). "
          "Gaps are relative to the certified optimum. Differences are QFA minus SA in cost units, so negative values favor QFA; wins and losses count seeds. "
          "In the first group the rows compare the rules on one workload each, not over a population of workloads. $p$-values are Holm-corrected over the 13 scenarios of the main, heterogeneous, and overload batteries and, separately, over the six non-adversarial ones.",
          "tab:ablation", "lrrrrrlrrr",
          [r" & \multicolumn{2}{c}{Infeasible proposals (\%)} & \multicolumn{2}{c}{Gap (\%)} & \multicolumn{5}{c}{Paired difference in mean cost} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-10}",
           r"Scenario & SA & QFA & SA & QFA & Mean & 95\% CI & Wins/losses & $p_{\mathrm{Holm}}$ & Effect \\"], body)

    rows = []
    for scenarios, title in TITLES:
        rows.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{title.split(';')[0]} ({len(scenarios)} scenarios)}}}} \\")
        for b in ["30", "100", "300", "1000", "3000"]:
            cells = [b]
            for start in ("best", "Arrival"):
                c = d[(d.start == start) & (d.budget == b) & d.scenario.isin(scenarios)]
                assert len(c) == len(scenarios)
                cells += [num(c.gap_SA.median(), 2), num(c.gap_QFA.median(), 2), "/".join(str(int((c.better == k).sum())) for k in ("QFA", "SA", "n.s."))]
            rows.append(" & ".join(cells) + r" \\")
    table("tab_ablation_budget",
          "Effect of the proposal rule by budget and starting schedule: median over the scenarios of the mean gap to the certified optimum (\\%), and number of scenarios in which the paired signed-rank test favors QFA, favors SA, or favors neither (Holm-corrected, $\\alpha=0.05$).",
          "tab:ablation-budget", "rrrcrrc",
          [r"Proposals per task & \multicolumn{3}{c}{Start: best greedy} & \multicolumn{3}{c}{Start: arrival order} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           r"and restart & SA gap & QFA gap & QFA/SA/neither & SA gap & QFA gap & QFA/SA/neither \\"], rows, sep=4)

    pd.set_option("display.width", 220, "display.max_columns", 40)
    print("infeasible proposals SA", p.infeasible_proposal_pct_SA.min(), p.infeasible_proposal_pct_SA.max(), "QFA max", p.infeasible_proposal_pct_QFA.max())
    print("accepted infeasible SA % of proposals", p.accepted_infeasible_pct_SA.min(), p.accepted_infeasible_pct_SA.max(), "| fallback QFA max", p.fallback_pct_QFA.max())
    print("units per infeasible proposal\n", p[["units_per_infeasible_proposal_SA", "units_per_infeasible_proposal_QFA"]].round(2).to_string())
    print("diff % of optimum", p.diff_pct_of_optimum.round(2).to_dict(), "| lower mean with QFA in", int((p.mean_diff < 0).sum()), "of", len(p))
    print("SA better:\n", d[d.better == "SA"][["scenario", "start", "budget", "gap_SA", "gap_QFA", "mean_diff", "ci_low", "ci_high", "p_holm", "rank_biserial"]].round(3).to_string(index=False))
    print("QFA better, by start and budget:\n", d[d.better == "QFA"].groupby(["start", "budget"]).scenario.apply(lambda s: [NAMES[x] for x in s]).to_string())
