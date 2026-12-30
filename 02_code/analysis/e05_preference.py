"""Control of the controlled scenarios: the same tasks with and without the preferred edge slot and server.

The two arms have different objectives, so their costs are never compared.  Each method is described by its gap to the
certified optimum of its own arm.  QFA against SA: paired Wilcoxon test, Holm over the scenarios of a battery and arm.

Usage: python -m analysis.e05_preference   -> 06_analysis/E05_preference_{summary,paired}.csv, tab_preference
"""

from __future__ import annotations

import pandas as pd

from analysis.e05 import label
from analysis.tex import num, table
from uavsched import stats
from uavsched.runner import ROOT, load_config, load_rows

OUT = ROOT / "06_analysis"
GREEDY = ["Arrival", "Cost", "EDF", "Priority"]
ARMS = ["published", "no_preference"]
TITLES = {"main": "Main", "non_adversarial": "Non-adversarial", "heterogeneous": "Heterogeneous", "overload": "Overload", "cloud_relief": "Cloud relief", "sweep": "Scalability sweep (unit tasks, adversarial releases)"}


def rows() -> pd.DataFrame:
    r = load_rows("E05_preference")
    r["feasible"] = r.feasible.astype(bool)
    g = r[r.method.isin(GREEDY)].copy()
    g["rank"] = (~g.feasible).astype(int)
    best = g.sort_values(["rank", "cost"], kind="stable").groupby(["battery", "config", "arm", "seed"], sort=False).head(1).drop(columns="rank").assign(method="BestGreedy")
    r = pd.concat([r, best], ignore_index=True)
    r["gap"] = 100 * (r.cost - r.optimum) / r.optimum
    return r


def matches_the_archive(r: pd.DataFrame) -> str:
    """The published arm must be the batteries E00 and E03 again."""
    old = load_rows("E00")
    old = old[old.type == "scenario"].set_index(["config", "seed", "method"]).cost
    new = r[(r.arm == "published") & (r.battery != "sweep") & ~r.method.isin(["MILP", "BestGreedy"])].set_index(["config", "seed", "method"]).cost
    both = pd.concat([old.rename("old"), new.rename("new")], axis=1, join="inner")
    sweep = load_rows("E03")
    sweep = sweep[sweep.start.isna() | ((sweep.start == "best") & (sweep.budget.isna() | (sweep.budget == 1000)))]
    also = pd.concat([sweep.set_index(["config", "seed", "method"]).cost.rename("old"), r[(r.arm == "published") & (r.battery == "sweep") & (r.method != "BestGreedy")].set_index(["config", "seed", "method"]).cost.rename("new")], axis=1, join="inner")
    return (f"published arm against E00: {len(both)} costs, largest difference {(both.old - both.new).abs().max():.1e}; against E03: {len(also)} costs, largest difference {(also.old - also.new).abs().max():.1e}")


def scenario(battery: str, config: str) -> str:
    if battery != "sweep":
        return label(config)
    _, _, policy, pressure, n = config.split("-")
    return f"$N={n[1:]}$, pressure {pressure[1:]}, growing {policy}"


def main() -> None:
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 300)
    r = rows()
    print(matches_the_archive(r))
    status = r[r.method == "Arrival"].groupby("arm").milp_status.value_counts().to_dict()
    print("optimum:", status)
    ok = r[r.feasible & (r.milp_status == "optimal")]
    keys = ["battery", "config", "arm"]
    gap = ok.groupby([*keys, "method"], sort=False).gap.mean().unstack()
    cost = ok.pivot_table(index=[*keys, "seed"], columns="method", values="cost")
    extra = pd.DataFrame({"seeds": r.groupby(keys).seed.nunique(), "feasible_arrival_pct": 100 * r[r.method == "Arrival"].groupby(keys).feasible.mean(), "feasible_QFA_pct": 100 * r[r.method == "QFA"].groupby(keys).feasible.mean(),
                          "gain_over_arrival_pct": (100 * (1 - cost.QFA / cost.Arrival)).groupby(keys).mean(), "improved_best_greedy_pct": (100 * (cost.QFA < cost.BestGreedy - 1e-9)).groupby(keys).mean(),
                          **{f"critical_slack_{m}": r[r.method == m].groupby(keys).critical_slack.mean() for m in ("Arrival", "EDF", "SA", "QFA", "MILP")}, **{f"critical_edge_{m}": r[r.method == m].groupby(keys).critical_edge.mean() for m in ("Arrival", "QFA", "MILP")},
                          **{f"critical_deadline_{m}": r[r.method == m].groupby(keys).deadline_critical.mean() for m in ("Arrival", "QFA", "MILP")}})
    d = gap.add_prefix("gap_").join(extra).reset_index()
    d.to_csv(OUT / "E05_preference_summary.csv", index=False)
    c = stats.compare(ok[ok.method != "MILP"], [("QFA", "SA")], keys, family=["battery", "arm"])
    c.to_csv(OUT / "E05_preference_paired.csv", index=False)
    show = ["battery", "config", "arm", "seeds", "gap_Arrival", "gap_BestGreedy", "gap_SA", "gap_QFA", "gain_over_arrival_pct", "improved_best_greedy_pct", "critical_slack_Arrival", "critical_slack_QFA", "critical_slack_MILP", "feasible_arrival_pct"]
    print(d.sort_values(["battery", "config", "arm"])[show].round(2).to_string(index=False))
    sig = c[c.p_holm < 0.05]
    print("QFA vs SA significant:", sig[["battery", "config", "arm", "mean_diff", "p_holm", "rank_biserial"]].round(4).to_string(index=False) if len(sig) else "none")

    wide = d.set_index(["battery", "config", "arm"])
    p = c.set_index(["battery", "config", "arm"])
    order = r.drop_duplicates(["battery", "config"])[["battery", "config"]]
    body = []
    for battery, title in TITLES.items():
        names = order[order.battery == battery].config.tolist()
        if battery != "sweep":
            names = sorted(names, key=[v["program_name"] for v in load_config("controlled_scenarios")["scenarios"].values()].index)
        else:
            names = sorted(names, key=lambda n: (int(n.rsplit("-n", 1)[1]), n))
        body.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{title}}}}} \\")
        for name in names:
            cells = []
            for arm in ARMS:
                x, q = wide.loc[(battery, name, arm)], p.loc[(battery, name, arm)]
                mark = "" if q.p_holm >= 0.05 else "$^{+}$" if q.rank_biserial < 0 else "$^{-}$"
                cells += [num(x.gap_Arrival, 1), num(x.gap_BestGreedy, 1), num(x.gap_SA, 1) + mark, num(x.gap_QFA, 1)]
            body.append(" & ".join([scenario(battery, name), *cells]) + r" \\")
    table("tab_preference",
          "Controlled scenarios with and without the preferred edge slot and server: mean gap to the certified optimum of the respective cost (\\%). Without the preference, an edge option costs its base cost plus the onboard charge per slot of waiting, whatever the server and the start slot. All other data of the instances are equal. SA and QFA start from the best greedy schedule at the base start temperature of 30 (Table~\\ref{tab:scalability-controls} uses 5), with one run per instance; both use the budgets of Table~\\ref{tab:generator-sizes}, and 1000 proposals per task in the sweep. Infeasible schedules (one of arrival order, in HET-H without the preference) are left out. $^+$, $^-$: SA significantly higher or lower than QFA (paired Wilcoxon test, Holm-corrected within each battery and cost, $p<0.05$).",
          "tab:preference", "lrrrrrrrr",
          [r" & \multicolumn{4}{c}{Cost with the preference (all other controlled results)} & \multicolumn{4}{c}{Cost without the preference} \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}", r"Scenario & Arrival & Best greedy & SA & QFA & Arrival & Best greedy & SA & QFA \\"], body, place="p")


if __name__ == "__main__":
    main()
