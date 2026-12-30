"""Scalability tables and figure: published sweep with certified optima (E00) and pressure-controlled sweep (E03).

Usage: python -m analysis.report_e03
"""

import numpy as np
import pandas as pd

from analysis.tex import LABEL, STYLE, num, table, write
from uavsched.runner import ROOT, load_rows

CORE = ["Arrival", "BestGreedy", "SA|Arrival|1000", "QFA|Arrival|1000", "SA|best|1000", "QFA|best|1000"]


def published() -> pd.DataFrame:
    r = load_rows("E00")
    r = r[r.type == "scale"].copy()
    r["gap"] = 100 * (r.cost - r.milp_cost) / r.milp_cost
    assert (r.milp_status == "optimal").all()
    return r


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 40)
    p = published()
    g = p.pivot_table(index="tasks", columns="method", values="gap").round(1)
    n = p.drop_duplicates(["tasks", "seed"]).groupby("tasks").agg(instances=("seed", "size"), pressure=("average_pressure", "mean"))
    print(n.join(g).to_string())
    print("feasible", p.groupby("method").feasible.mean().to_dict())

    s = pd.read_csv(ROOT / "06_analysis" / "E03_summary.csv")
    s = s[s.group != "published_rule"]
    names = {"base": "--", "capacity": "Capacity", "servers": "Servers"}
    body = []
    for (workload, order, pressure), block in s.sort_values(["workload", "order", "target_pressure"], ascending=[False, True, True]).groupby(["workload", "order", "target_pressure"], sort=False):
        title = {"unit": "Unit demand and duration", "heterogeneous": "Heterogeneous demand and duration"}[workload] + {"adversarial": ", ordinary tasks first", "uncorrelated": ", priority independent of release"}[order]
        body.append(rf"\multicolumn{{10}}{{l}}{{\textit{{{title}, average edge pressure {pressure:g}}}}} \\")
        gaps = block[[f"gap|{m}" for m in CORE]]
        if gaps.max().max() < 0.05:  # no contention: one row for all configurations
            assert (block.certified == block.seeds).all() and (block["feasible|Arrival"] == 100).all()
            print("condensed:", len(block), "configurations, largest gap", gaps.max().max())
            body.append(" & ".join(["Both", f"{block.tasks.min()}--{block.tasks.max()}", f"{block.certified.sum()}/{block.seeds.sum()}", *["0.0"] * len(CORE), "100"]) + r" \\")
            continue
        rank = {"base": 0, "capacity": 1, "servers": 2}
        for r in block.sort_values(["policy", "tasks"], key=lambda c: c.map(rank) if c.name == "policy" else c).to_dict("records"):
            body.append(" & ".join([names[r["policy"]], str(r["tasks"]), f"{r['certified']}/{r['seeds']}", *(num(r[f"gap|{m}"], 1) for m in CORE), num(r["feasible|Arrival"], 0)]) + r" \\")
    table("tab_scalability_pressure",
          "Scalability with controlled contention: mean gap to the certified optimum (\\%), over the instances certified within 120~s. Average edge pressure is the total edge work of the tasks divided by the total edge capacity over the horizon; it is held constant as $N$ grows either by enlarging the capacity of two servers or by adding servers (with heterogeneous tasks, constant on average). "
          "The first row covers the nine configurations without contention. SA and QFA use 1000 proposals per task and restart and start from arrival order or from the best greedy schedule. The last column is the share of feasible arrival-order schedules (\\%), and the mean gap of arrival order covers only these: at most two instances with heterogeneous tasks at $N=1000$, and none where a dash is shown. All other schedules in the table are feasible.",
          "tab:scalability-pressure", "lrrrrrrrrr",
          [r" & & & & & \multicolumn{2}{c}{Start: arrival order} & \multicolumn{2}{c}{Start: best greedy} & Arrival \\", r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
           r"Growth & $N$ & Certified & Arrival & Best greedy & SA & QFA & SA & QFA & feasible \\"], body)
    others = [c for c in s if c.startswith("feasible|") and c.split("|", 1)[1] in CORE + ["MILP"] and c != "feasible|Arrival"]
    print("lowest feasible share", s[others].min().to_dict())

    panels = []
    for i, (policy, title) in enumerate([("capacity", "(a) Two servers, growing capacity"), ("servers", "(b) Growing number of servers")]):
        c = s[(s.group == "core") & (s.target_pressure == 1.25) & s.policy.isin(["base", policy])].sort_values("tasks")
        lines = []
        for key, method, dash in [("Arrival", "Arrival", ""), ("SA|Arrival|1000", "SA", ""), ("QFA|Arrival|1000", "QFA", ""), ("BestGreedy", "BestGreedy", ""), ("QFA|best|1000", "QFA", ",densely dashed,mark options={solid}")]:
            pts = " ".join(f"({t},{v:.4g})" for t, v in zip(c.tasks, c[f"gap|{key}"]))
            lines.append(rf"\addplot[{STYLE[method]},thick,mark size=1.8pt{dash}] coordinates {{{pts}}};")
        legend = "\\legend{Arrival order,SA from arrival,QFA from arrival,Best greedy,QFA from best greedy}\n" if i == 0 else ""
        panels.append(f"""\\nextgroupplot[title={{{title}}}{', ylabel={Gap to optimum (\\%)}' if i == 0 else ''}{', legend to name=scalelegend, legend columns=3' if i == 0 else ''}]
""" + "\n".join(lines) + "\n" + legend)
    write("fig_scalability_pressure", r"""\begin{tikzpicture}
\begin{groupplot}[
group style={group size=2 by 1,horizontal sep=1.3cm},
academicPlot,
width=0.49\textwidth,height=0.30\textheight,
xmode=log,ymode=log,
xtick={50,100,250,500,1000},xticklabels={50,100,250,500,1000},
ytick={5,10,20,50,100,200},yticklabels={5,10,20,50,100,200},
minor tick style={draw=none},
ymin=5,ymax=350,xlabel={Tasks $N$},
]
""" + "".join(panels) + r"""\end{groupplot}
\node at ($(group c1r1.south)!0.5!(group c2r1.south)$) [below=1.0cm] {\pgfplotslegendfromname{scalelegend}};
\end{tikzpicture}""")
