"""Controls of the scalability sweep: equal run time, warm-start temperature and budget per option.

Rows of E03_controls are joined with those of E03 (same instances).  Tests: QFA against
SA with the same run time, for each start; Holm over the configurations of a group.
Improvement over the best greedy schedule is described, not tested.  The rows of SA with
the run time of QFA come from E03_equal_time, whose time ratios were measured with the
full budget; analysis.e03_equal_time compares them with those of the first ratios.

Usage: python -m analysis.e03_controls      (after analysis.e03)
"""

from __future__ import annotations

import json

import pandas as pd

from analysis.e03 import rows as main_rows
from analysis.tex import num, table
from uavsched import stats
from uavsched.runner import CONFIGS, ROOT, RUNS, load_rows

OUT = ROOT / "06_analysis"
GROUPS = {"core": "Unit demand and duration, ordinary tasks first", "order": "Unit demand and duration, priority independent of release", "heterogeneous": "Heterogeneous demand and duration, ordinary tasks first"}
GROWTH = {"base": "--", "capacity": "Capacity", "servers": "Servers"}
KEPT = {"Arrival": "Arrival", "BestGreedy": "BestGreedy", "SA|Arrival|1000": "arrival SA", "QFA|Arrival|1000": "arrival QFA", "SA|best|1000": "hot SA", "QFA|best|1000": "hot QFA", "MILP": "MILP"}
NEW = {("same_time", "SA_time"): "arrival SA_time", ("warm", "SA"): "warm SA", ("warm", "SA_time"): "warm SA_time", ("warm", "QFA"): "warm QFA", ("per_option", "SA"): "option SA", ("per_option", "QFA"): "option QFA"}


def stored(batteries: tuple[str, ...]) -> pd.DataFrame:
    return pd.concat([load_rows(b) for b in batteries if (RUNS / b / "jobs.jsonl").exists()], ignore_index=True)


def rows(first_ratio: bool = False) -> pd.DataFrame:
    old = main_rows()
    old = old[old.method.isin(KEPT) & (old.group != "published_rule")].copy()
    old["method"] = old.method.map(KEPT)
    facts = old.drop_duplicates(["config", "seed"]).set_index(["config", "seed"])[["group", "policy", "target_pressure", "tasks", "milp_status", "milp_cost"]]
    new = stored(("E03_controls", "E03_controls_large"))
    if not first_ratio:  # without scarce capacity the first rows stay: every method ends at the optimum
        again = stored(("E03_equal_time", "E03_equal_time_large"))
        replaced = (new.method == "SA_time") & new.config.isin(again.config.unique())
        assert replaced.sum() == len(again), (int(replaced.sum()), len(again))
        new = pd.concat([new[~replaced], again], ignore_index=True)
    new["method"] = [NEW[a, m] for a, m in zip(new.arm, new.method)]
    new = new.join(facts, on=["config", "seed"])
    keep = ["config", "seed", "method", "feasible", "cost", "runtime_s", "options_per_task", *facts.columns]
    r = pd.concat([old.reindex(columns=keep), new[keep]], ignore_index=True)
    r["feasible"] = r.feasible.astype(bool)
    return r[r.config.isin(new.config.unique())]


def infeasible_note(r: pd.DataFrame) -> str:
    """Caption sentence about infeasible outputs of the controls, which are left out of the means."""
    bad = r[~r.feasible & (r.target_pressure > 1) & ~r.method.isin(["Arrival"])]
    assert len(bad) == 1 and bad.method.iloc[0] == "warm SA" and bad.config.iloc[0] == "het-adv-base-p2.5-n50", bad
    return "All schedules are feasible except one of SA at the low temperature (heterogeneous, $N=50$, pressure 2.5), which is left out of its mean."


def main() -> None:
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 300)
    r = rows()
    options = r.dropna(subset=["options_per_task"]).drop_duplicates(["config", "seed"]).groupby("config").options_per_task.mean()
    certified = r[r.feasible & (r.milp_status == "optimal")]
    gap = (100 * (certified.cost - certified.milp_cost) / certified.milp_cost).groupby([certified.config, certified.method]).mean().unstack()
    info = r.drop_duplicates("config").set_index("config")[["group", "policy", "target_pressure", "tasks"]]
    d = info.join(options).join(gap)
    d.to_csv(OUT / "E03_controls_summary.csv")
    pairs = [("arrival QFA", "arrival SA"), ("arrival QFA", "arrival SA_time"), ("warm QFA", "warm SA"), ("warm QFA", "warm SA_time"), ("warm QFA", "BestGreedy"), ("warm SA_time", "BestGreedy")]
    c = stats.compare(r[r.method != "MILP"], pairs, ["group", "policy", "target_pressure", "tasks", "config"], family=["group", "method", "reference"], constructed=lambda cell, method, reference: reference == "BestGreedy")
    c.to_csv(OUT / "E03_controls_paired.csv", index=False)
    contended = c[c.target_pressure > 1]
    for (m, x), g in contended.groupby(["method", "reference"], sort=False):
        if x == "BestGreedy":
            print(f"{m} vs {x}: improved {int(g.wins.sum())} of {int(g.n.sum())}; with N <= 100: {int(g[g.tasks <= 100].wins.sum())} of {int(g[g.tasks <= 100].n.sum())}; mean gain % {g.gain_pct.mean():.2f}")
        else:
            print(f"{m} vs {x}: lower in {int(((g.p_holm < 0.05) & (g.rank_biserial < 0)).sum())}, higher in {int(((g.p_holm < 0.05) & (g.rank_biserial > 0)).sum())} of {len(g)} configurations with scarce capacity")
    print(d.sort_values(["group", "target_pressure", "policy", "tasks"]).round(1).to_string())
    print("lowest feasible share", r.groupby("method").feasible.mean().round(4).to_dict())

    t = json.loads((CONFIGS / "E03_controls.calibration.json").read_text(encoding="utf-8"))["t_start"]
    p = c.set_index(["config", "method", "reference"])

    def cell(config: str, method: str, qfa: str) -> str:
        q = p.loc[(config, qfa, method)]
        mark = "" if q.p_holm >= 0.05 else "$^{+}$" if q.rank_biserial < 0 else "$^{-}$"
        return num(d.loc[config, method], 1) + mark

    body = []
    for (group, pressure), block in d[d.target_pressure > 1].groupby(["group", "target_pressure"], sort=False):
        body.append(rf"\multicolumn{{13}}{{l}}{{\textit{{{GROUPS[group]}, average edge pressure {pressure:g}}}}} \\")
        rank = {"base": 0, "capacity": 1, "servers": 2}
        for config, x in block.sort_values(["policy", "tasks"], key=lambda s: s.map(rank) if s.name == "policy" else s).iterrows():
            body.append(" & ".join([GROWTH[x.policy], str(int(x.tasks)), num(x.options_per_task, 0), num(x.BestGreedy, 1), cell(config, "arrival SA", "arrival QFA"), cell(config, "arrival SA_time", "arrival QFA"), num(x["arrival QFA"], 1),
                                    num(x.get("option SA"), 1), num(x.get("option QFA"), 1), cell(config, "warm SA", "warm QFA"), cell(config, "warm SA_time", "warm QFA"), num(x["warm QFA"], 1), num(p.loc[(config, "warm QFA", "BestGreedy")].improved_pct, 0)]) + r" \\")
    table("tab_scalability_controls",
          f"Controls of the scalability sweep in the configurations with scarce capacity: mean gap to the certified optimum (\\%). SA$_t$ is SA with a larger number of proposals, calibrated by time measurements on separate instances to approximate the run time of QFA; this comparison is exploratory (Table~\\ref{{tab:achieved-times}}). Fixed budget: 1000 proposals per task and restart. Options per task: mean over the instances. Proportional budget: 1000 proposals for every 36 options of a task. Low temperature: start from the best greedy schedule at a start temperature of {t:g}, chosen on separate seeds, instead of 30. $^+$, $^-$: cost significantly higher or lower than that of QFA in the same block (paired Wilcoxon test, $p<0.05$, Holm-corrected over all configurations of each scenario group; the first group includes nine with pressure 0.5, which are not listed because all their differences are zero). The last column is the share of instances in which QFA improves the best greedy schedule (\\%). {infeasible_note(r)}",
          "tab:scalability-controls", "lrrrrrrrrrrrr",
          [r" & & Options & Best & \multicolumn{3}{c}{Arrival order, fixed budget} & \multicolumn{2}{c}{Proportional} & \multicolumn{4}{c}{Best greedy, low temperature} \\", r"\cmidrule(lr){5-7}\cmidrule(lr){8-9}\cmidrule(lr){10-13}",
           r"Growth & $N$ & per task & greedy & SA & SA$_t$ & QFA & SA & QFA & SA & SA$_t$ & QFA & Improved \\"], body, place="p")


if __name__ == "__main__":
    main()
