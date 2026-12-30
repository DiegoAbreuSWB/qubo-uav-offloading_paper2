"""Equal run time in the scalability sweep: decisions with the first time ratios and with those of the full budget.

Families and tests are those of analysis.e03_controls.  Also counts the decisions under two other families: all 47
configurations together, and each group without the nine configurations with pressure 0.5.

Usage: python -m analysis.e03_equal_time   -> 06_analysis/E03_equal_time.csv
"""

from __future__ import annotations

import json

import pandas as pd

from analysis.e03_controls import rows
from uavsched import stats
from uavsched.runner import CONFIGS, ROOT

NAMES = {"Arrival": ("arrival QFA", "arrival SA_time"), "best": ("warm QFA", "warm SA_time")}


def tests(r: pd.DataFrame, family: list[str]) -> pd.DataFrame:
    c = stats.compare(r[r.method != "MILP"], list(NAMES.values()), ["group", "policy", "target_pressure", "tasks", "config"], family=family)
    c["better"] = ["n.s." if p >= 0.05 else "QFA" if e < 0 else "SA" for p, e in zip(c.p_holm, c.rank_biserial)]
    return c


def main() -> None:
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 300)
    ratio = {k: json.loads((CONFIGS / f"{b}.time_ratio.json").read_text(encoding="utf-8"))["ratio"] for k, b in (("first", "E03_controls"), ("full", "E03_equal_time"))}
    start = {reference: s for s, (_, reference) in NAMES.items()}
    out = {}
    for k in ("first", "full"):
        r = rows(first_ratio=k == "first")
        usual = ["group", "method", "reference"]
        c = tests(r, usual)
        c = c[c.target_pressure > 1]
        for title, family, data in (("groups, with pressure 0.5", usual, r), ("one family of 47", ["method", "reference"], r), ("groups, without pressure 0.5", usual, r[r.target_pressure > 1])):
            x = tests(data, family)
            x = x[x.target_pressure > 1]
            print(f"{k} ratios, {title}:", {start[ref]: g.better.value_counts().to_dict() for ref, g in x.groupby("reference")})
        print(c.groupby(["reference", "policy"]).better.value_counts().unstack(fill_value=0).to_string())
        ok = r[r.feasible & (r.milp_status == "optimal")]
        gap = (100 * (ok.cost / ok.milp_cost - 1)).groupby([ok.config, ok.method]).mean()
        c["start"] = c.reference.map(start)
        c[f"ratio_{k}"] = [ratio[k][n][s] for n, s in zip(c.config, c.start)]
        c["gap_QFA"] = [gap[n, m] for n, m in zip(c.config, c.method)]
        c[f"gap_SA_{k}"] = [gap[n, m] for n, m in zip(c.config, c.reference)]
        out[k] = c.set_index(["config", "start"])
    a, b = out["first"], out["full"].loc[out["first"].index]
    t = b[["group", "policy", "target_pressure", "tasks", "n", "gap_QFA"]].assign(ratio_first=a.ratio_first, ratio_full=b.ratio_full, gap_SA_first=a.gap_SA_first, gap_SA_full=b.gap_SA_full, p_holm_first=a.p_holm, p_holm_full=b.p_holm, rank_biserial_full=b.rank_biserial, better_first=a.better, better_full=b.better)
    t.reset_index().to_csv(ROOT / "06_analysis" / "E03_equal_time.csv", index=False)
    print(t[t.better_first != t.better_full].round(3).to_string())
    change = 100 * (t.ratio_full / t.ratio_first - 1)
    print("change of the ratio (%), by policy"); print(change.groupby(t.policy).agg(["min", "median", "max"]).round(1).to_string())
    print("ratios", t.ratio_full.min(), t.ratio_full.max(), "| larger than 5%:", int((change > 5).sum()), "of", len(t), "| decisions changed:", int((t.better_first != t.better_full).sum()))


if __name__ == "__main__":
    main()
