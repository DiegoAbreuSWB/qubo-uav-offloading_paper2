"""Penalty tables and figure (E02 controlled, E02_physical, explicit QUBO) for the manuscript.

Usage: python -m analysis.report_e02
"""

import numpy as np
import pandas as pd

from analysis.tex import NAMES, STYLE, num, table, write
from uavsched.runner import ROOT

A = ROOT / "06_analysis"
c = pd.read_csv(A / "E02_penalty_curves.csv")
c = c[c.split == "evaluation"]
scales = sorted(c.scale.unique())
WANTED = [("overload_small", "Overload-S"), ("overload_medium", "Overload-M"), ("uplink2-adv", "Uplink, 2 shares"), ("uplink1-adv", "Uplink, 1 share")]

if __name__ == "__main__":
    present = [w for w in WANTED if (c.scenario == w[0]).any()]
    body = []
    for key, title in present:
        for m in ("SA", "QFA"):
            r = c[(c.scenario == key) & (c.method == m)].set_index("scale")
            body.append(" & ".join([title if m == "SA" else "", m] + [f"{num(r.feasible_pct[s], 1)} ({num(r.gap_pct[s], 1) if r.instances_in_gap[s] == r.instances[s] else '--'})" if s in r.index else "" for s in scales]) + r" \\")
    table("tab_penalty",
          "Feasible outputs (\\%) and, in parentheses, mean gap to the certified optimum (\\%) as the capacity weights are scaled. The gap uses the feasible outputs and is given only when every instance has at least one. "
          "The seeds differ from those used to choose the scale; in the overload scenarios both sets of seeds describe the same tasks. Uplink rows: component battery, critical tasks last; the normalized scenarios were not run at 16 and 32 times the base weights. The other scenarios tested (Tiny, Small-H, Medium-H, Large-H, ME-H, the three heterogeneous ones, and Overload-ME) are omitted because every output is feasible at every scale.",
          "tab:penalty", "ll" + "r" * len(scales), [r"Scenario & Method & \multicolumn{%d}{c}{Scale of the base weights} \\" % len(scales), r"\cmidrule(lr){3-%d}" % (2 + len(scales)), " & & " + " & ".join(f"{s:g}$\\times$" for s in scales) + r" \\"], body, sep=3)
    rest = c[~c.scenario.isin([w[0] for w in WANTED])]
    print("other scenarios: lowest feasible %", rest.feasible_pct.min(), "| n scenarios", rest.scenario.nunique())
    spread = rest.pivot_table(index=["scenario", "method"], columns="scale", values="gap_pct")
    print("largest change of the mean gap across scales (pp)", (spread.max(axis=1) - spread.min(axis=1)).round(2).sort_values().tail(6).to_dict())
    print("largest excess", c.groupby(["scenario", "method"]).max_excess.max()[lambda x: x > 0].to_dict())

    q = pd.read_csv(A / "E02_explicit_qubo_weights.csv")
    CURVES = [("overload_small", "Overload-S", ""), ("overload_medium", "Overload-M", ",densely dashed,mark options={solid}"), ("uplink1-adv", "uplink, 1 share", ",densely dotted,mark options={solid}")]

    def curves(column: str, factor: float = 1.0, complete: bool = True) -> str:
        """One line per condition and method; cost and gap only where every instance has a feasible run."""
        lines = []
        for key, _, dash in CURVES:
            for m in ("SA", "QFA"):
                r = c[(c.scenario == key) & (c.method == m)].sort_values("scale")
                r = r[r.instances_in_gap == r.instances] if complete else r
                lines.append(rf"\addplot[{STYLE[m]},thick,mark size=1.6pt{dash}] coordinates {{{' '.join(f'({s:g},{factor * v:.4g})' for s, v in zip(r.scale, r[column]))}}};")
        return "\n".join(lines)

    right = []
    for fam, style, name in [("unit", "plotGreen,mark=diamond*", "Unit"), ("multislot", "plotOrange,mark=square*", "Multi-slot"), ("uplink", "plotGray,mark=triangle*", "Uplink")]:
        r = q[q.family == fam].sort_values("factor")
        right.append(rf"\addplot[{style},thick,mark size=1.6pt] coordinates {{{' '.join(f'({s:g},{v:.4g})' for s, v in zip(r.factor, r.matches_optimum_pct))}}};")
    legend = ",".join(rf"{m}: {title}".replace(", ", "{,} ") for _, title, _ in CURVES for m in ("SA", "QFA"))
    ticks = "xmin=0.21,xmax=38,xtick={0.25,1,4,16},xticklabels={0.25,1,4,16}"
    write("fig_penalty", r"""\begin{tikzpicture}
\begin{groupplot}[
group style={group size=2 by 2,horizontal sep=1.7cm,vertical sep=2.0cm},
academicPlot,
width=0.49\textwidth,height=0.25\textheight,
xmode=log,log basis x=2,minor tick style={draw=none},
]
\nextgroupplot[title={(a) Feasible outputs},xlabel={Scale of the base weights},ylabel={Feasible outputs (\%)},ymin=-4,ymax=104,ytick={0,25,50,75,100},""" + ticks + r"""]
""" + curves("feasible_pct", complete=False) + r"""
\nextgroupplot[title={(b) Cost},xlabel={Scale of the base weights},ylabel={Mean cost (thousands)},ymin=0,""" + ticks + r"""]
""" + curves("cost_feasible", 1e-3) + r"""
\nextgroupplot[title={(c) Gap to the optimum},xlabel={Scale of the base weights},ylabel={Mean gap (\%)},ymin=0,""" + ticks + r""",legend style={at={(0.45,-0.36)},anchor=north,legend columns=2,draw=none,font=\footnotesize,cells={anchor=west},/tikz/every even column/.append style={column sep=0.3cm}}]
""" + curves("gap_pct") + r"""
\legend{""" + legend + r"""}
\nextgroupplot[title={(d) Explicit QUBO},xlabel={Factor on the sufficient weight},ylabel={Optimum recovered (\%)},ymin=-4,ymax=104,ytick={0,25,50,75,100},xtick={0.01,0.05,0.25,1,4},xticklabels={0.01,0.05,0.25,1,4},legend style={at={(0.5,-0.36)},anchor=north,legend columns=1,draw=none,font=\footnotesize,cells={anchor=west}}]
""" + "\n".join(right) + r"""
\legend{Unit durations,Multi-slot tasks,Shared uplink}
\end{groupplot}
\end{tikzpicture}""")
