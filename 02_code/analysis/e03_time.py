"""Run time of the solvers against N, measured alone in one process (E03_time, pressure 1.25).

QFA draws its proposal until an option fits; ``QFA_scan`` lists all fitting options, as in the original
implementation.  Both have the same law.  Times are medians over five instances per size.

Usage: python -m analysis.e03_time
"""

from __future__ import annotations

import pandas as pd

from analysis.tex import num, table
from uavsched.runner import ROOT, load_rows

def ms(seconds: float) -> str:
    """Milliseconds with about two significant digits."""
    v = 1000 * seconds
    return num(v, 0 if v >= 10 else 1 if v >= 1 else 2)


if __name__ == "__main__":
    rows = load_rows("E03_time")
    rows["label"] = rows.method + rows.budget.map(lambda b: "" if pd.isna(b) else f"@{b:g}")
    t = rows.pivot_table(index=["policy", "tasks"], columns="label", values="runtime_s", aggfunc="median")
    options = rows.assign(per_task=rows.options / rows.tasks).groupby(["policy", "tasks"]).per_task.mean()
    out = t.assign(options_per_task=options)
    out.to_csv(ROOT / "06_analysis" / "E03_time_summary.csv")
    pd.set_option("display.width", 220, "display.max_columns", 40)
    print(out.round(4).to_string())
    print("MILP status", rows[rows.method == "MILP"].groupby(["policy", "tasks"]).status.value_counts().to_dict())
    names = {"base": ("Two servers", 0), "capacity": ("Growing capacity", 1), "servers": ("Growing number of servers", 2)}
    body, last = [], None
    for (policy, tasks), r in sorted(out.iterrows(), key=lambda x: (names[x[0][0]][1], x[0][1])):
        greedy = max(r[g] for g in ("Arrival", "Cost", "EDF", "Priority"))
        body.append(" & ".join([names[policy][0] if policy != last else "", str(tasks), num(r.options_per_task, 0), ms(greedy), *(ms(r[k]) for k in ("SA@1000", "QFA@1000", "QFA_scan@1000", "MILP")), num(r["QFA@1000"] / r["SA@1000"], 1), num(r["QFA_scan@1000"] / r["SA@1000"], 1)]) + r" \\")
        last = policy
    table("tab_runtime",
          "Run time against size at edge pressure 1.25: median over five instances, one process on an otherwise idle machine, compiled code with incremental scoring. SA and QFA use 1000 proposals per task and restart and three restarts. Drawn and listed: the biased proposal is drawn until an option fits, or chosen from the list of all fitting options, as in the original implementation; both have the same distribution. Greedy: slowest of the four rules.",
          "tab:runtime", "lrrrrrrrrr",
          [r"& & Options & \multicolumn{5}{c}{Run time (ms)} & \multicolumn{2}{c}{QFA/SA} \\", r"\cmidrule(lr){4-8}\cmidrule(lr){9-10}",
           r"Resources & $N$ & per task & Greedy & SA & QFA, drawn & QFA, listed & MILP & Drawn & Listed \\"], body)
