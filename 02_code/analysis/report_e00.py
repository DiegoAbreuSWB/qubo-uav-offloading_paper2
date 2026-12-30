"""Exact certification of the 1,040 published instances and of the published scalability sweep (E00).

Usage: python -m analysis.report_e00
"""

import numpy as np
import pandas as pd

from analysis.tex import num, table
from uavsched.runner import ROOT, load_rows

NAMES = {"tiny_exact": "Tiny", "small_medium": "Small-M", "small_high": "Small-H", "medium_high": "Medium-H", "larger_high": "Large-H", "multi_edge_medium": "ME-M", "multi_edge_high": "ME-H"}
GROUPS = [("main", "Main"), ("heterogeneous", "Heterogeneous"), ("non_adversarial", "Non-adversarial"), ("overload", "Overload"), ("cloud_relief", "Cloud relief")]

rows = load_rows("E00_regression") if (ROOT / "05_runs" / "E00_regression").exists() else load_rows("E00")
s = rows[rows.type == "scenario"].copy()
s["gap"] = 100 * (s.cost - s.milp_cost) / s.milp_cost
s["hit"] = 100.0 * ((s.cost - s.milp_cost).abs() < 1e-6)
s["agree"] = (s.milp_status == "optimal") & (s.bnb_status == "optimal") & ((s.milp_cost - s.bnb_cost).abs() < 1e-6)

if __name__ == "__main__":
    from uavsched import legacy_bridge as lb
    body, total = [], 0
    for key, title in GROUPS:
        g = s[s.battery == key]
        body.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{title}}}}} \\")
        for config in [c["name"] for c in lb.configs(key)]:
            c = g[g.config == config]
            one = c.drop_duplicates("seed")
            total += len(one)
            name = lb.LABELS.get(config, NAMES.get(config, config))
            cell = [name, str(len(one)), f"{int(one.agree.sum())}/{len(one)}", num(100 * one.lp_integral.astype(float).mean(), 0)]
            for m in ("Priority", "Local", "SA", "QFA"):
                x = c[c.method == m]
                assert x.feasible.astype(bool).all(), (config, m)
                cell.append(f"{num(x.gap.mean())} / {num(x.hit.mean(), 0)}")
            cell.append(num(one.milp_runtime_s.median() * 1000, 0))
            body.append(" & ".join(cell) + r" \\")
    print("instances", total, "agreement", int(s.drop_duplicates(["config", "seed"]).agree.sum()))
    table("tab_certification",
          "Exact certification of the normalized batteries: mean gap to the optimum (\\%) and share of instances solved to optimality (\\%). "
          "The optimum of every instance is certified by HiGHS and by branch-and-bound, with equal values. LP integral: share of instances whose linear relaxation already has an integral optimum. "
          "MILP time: median over the instances, recorded while eight processes ran in parallel. Every schedule of the four methods is feasible.",
          "tab:certification", "lrrrrrrrr",
          [r" & & & & \multicolumn{4}{c}{Mean gap / optimal (\%)} & \\", r"\cmidrule(lr){5-8}",
           r"Scenario & Instances & Certified & LP integral (\%) & Priority & Local search & SA & QFA & MILP time (ms) \\"], body, sep=4)
    sc = rows[rows.type == "scale"].copy()
    print(sc.columns.tolist())
