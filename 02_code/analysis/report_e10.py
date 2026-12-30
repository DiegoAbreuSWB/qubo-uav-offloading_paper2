"""Compact QAOA battery (E10): summary, tables and figure.

"Extended range" in the text = protocol ``full_range`` of the battery: beta over its whole period and gamma up to 4 pi,
which is a declared limit and not the whole range of gamma (see the boxes of ``range_check``).

Unit: the distinct Hamiltonian.  Instances with the same pair coefficients are copies
of one problem and are averaged first; the three sampling seeds of a circuit are
averaged before that.  Noise-free values are exact, so no test is attached to them.

Usage: python -m analysis.report_e10
"""

import json

import numpy as np
import pandas as pd

from analysis.tex import num, table, write
from uavsched.runner import ROOT, load_config, load_rows

OUT, CFG = ROOT / "06_analysis", load_config("E10")
BACKENDS = CFG["backends"]
SHORT = {"ideal": "Ideal", "FakeJakartaV2": "Jakarta", "FakeGuadalupeV2": "Guadalupe", "FakeSherbrooke": "Sherbrooke", "FakeBrisbane": "Brisbane", "FakeKyoto": "Kyoto"}
METRICS = ["success", "normalised_gap", "surrogate_feasible", "tv_to_uniform"]


def per_problem(rows: pd.DataFrame, by: list[str], values: list[str]) -> pd.DataFrame:
    one = rows.groupby(["qubits", "hamiltonian", "instance", *by], as_index=False)[values].mean()
    return one.groupby(["qubits", "hamiltonian", *by], as_index=False)[values].mean()


if __name__ == "__main__":
    pd.set_option("display.width", 240, "display.max_columns", 40, "display.max_rows", 400)
    rows = load_rows("E10")
    exact, sampled, inst = rows[rows.kind == "statevector"], rows[rows.kind == "sampled"], rows[rows.kind == "instance"]
    full = exact[exact.protocol == "full_range"]
    print("instances", len(inst), "| largest deviation from Qiskit", full.max_abs_error_vs_qiskit.max(), "| cross-pair terms", int(inst.cross_pair_terms.sum()), "| degeneracy", inst.degeneracy.unique())
    print("optimum decodes to a feasible schedule in", int(inst.decoded_feasible.sum()), "| exceptions:", inst[~inst.decoded_feasible.astype(bool)][["instance", "decoded_change", "optimum"]].to_dict("records"),
          "| energy equals the real cost change in", int((inst.decoded_change - inst.optimum).abs().lt(1e-6).sum()))
    print("starts that met the tolerance, per r\n", full.groupby("r")[["converged_starts", "starts_within_1pct", "evaluations", "optimiser_s"]].describe().T.to_string())
    print("not compatible:", rows[rows.kind == "not_compatible"].groupby(["backend", "qubits"]).instance.nunique().to_dict())
    counts = inst.groupby("qubits").agg(instances=("instance", "size"), problems=("hamiltonian", "nunique"))
    uniform = per_problem(rows[rows.kind == "uniform_exact"], [], METRICS).groupby("qubits")[METRICS].mean()
    e = per_problem(exact, ["protocol", "r"], METRICS)
    e.to_csv(OUT / "E10_per_problem.csv", index=False)
    mean = e.groupby(["qubits", "protocol", "r"])[METRICS].mean()
    s = per_problem(sampled, ["backend", "r"], METRICS + ["transpiled_depth", "two_qubit_gates", "max_two_qubit_error", "max_readout_error"])
    noisy = s.groupby(["qubits", "backend", "r"]).mean(numeric_only=True)
    noisy.to_csv(OUT / "E10_noise.csv")
    box = per_problem(rows[rows.kind == "range_check"], ["box", "step"], ["success", "gamma", "beta", "expected_cost"])
    boxes = box.groupby(["qubits", "step", "box"]).success.mean().unstack()
    print("problems\n", counts.to_string(), "\nuniform\n", uniform.round(4).to_string(), "\nexact\n", mean.round(4).to_string(), "\nrange of r=1\n", (100 * boxes).round(2).to_string(), "\nnoise\n", noisy.round(4).to_string())
    check = full[full.r == 1].merge(rows[(rows.kind == "range_check") & (rows.box == "4x1") & (rows.step == "refined")][["instance", "expected_cost"]], on="instance", suffixes=("", "_grid"))
    print("r=1: multi-start minus refined grid, expected cost, min/max", (check.expected_cost - check.expected_cost_grid).min(), (check.expected_cost - check.expected_cost_grid).max())
    above = exact.merge(rows[rows.kind == "uniform_exact"][["instance", "success"]], on="instance", suffixes=("", "_uniform"))
    print("instances above uniform\n", above.assign(up=above.success > above.success_uniform).groupby(["protocol", "r", "qubits"]).up.agg(["sum", "size"]).unstack().to_string())

    archived = pd.read_csv(ROOT / "01_audit" / "historical_results" / "outputs" / "qiskit_compact_conflict_battery" / "compact_conflict_depth_details.csv")
    archived = archived[archived.backend == "AerSimulator_ideal"][["instance", "depth_p", "exact_p_optimum_per_shot", "exact_expected_cost"]].rename(columns={"depth_p": "r"})
    same = exact[exact.protocol == "first_submission"].merge(archived, on=["instance", "r"], how="inner")
    print("first-submission procedure against the archived values:", len(same), "of", len(archived), "archived pairs matched | largest difference in success", (same.success - same.exact_p_optimum_per_shot).abs().max(),
          "in expected cost", (same.expected_cost - same.exact_expected_cost).abs().max())
    per_q = inst[["instance", "qubits"]].merge(archived, on="instance").groupby(["qubits", "r"]).exact_p_optimum_per_shot.agg(["mean", "size"])
    print("archived means per instance\n", per_q.round(4).to_string())
    pq = sampled[sampled.backend != "ideal"].groupby("backend")[["max_two_qubit_error", "max_readout_error"]].max()
    print("worst coupler and readout error used\n", pq.round(4).to_string())

    # Numbers quoted in the text of the paper (08_manuscript/tools reads this file).
    up = above.assign(up=above.success > above.success_uniform)
    draws = rows[rows.kind == "uniform_sampled"].merge(inst[["instance", "optimum"]], on="instance", suffixes=("_draw", ""))
    real = noisy.success.unstack("r").loc[lambda t: ~t.index.get_level_values("backend").isin(["ideal", "FakeKyoto"])]
    real_ok = noisy.surrogate_feasible.loc[lambda t: ~t.index.get_level_values("backend").isin(["ideal", "FakeKyoto"])]
    facts = {"instances": len(inst), "problems": int(counts.problems.sum()), "qubits": [int(q) for q in counts.index],
             "uniform": [float(uniform.success[q]) for q in counts.index],
             "success": {f"{p} r={r}": [float(mean.success[(q, p, r)]) for q in counts.index] for p in ("first_submission", "full_range") for r in (1, 2, 3)},
             "above_uniform": {f"{p} r={int(r)}": {int(q): [int(g.up.sum()), len(g)] for q, g in cell.groupby("qubits")} for (p, r), cell in up.groupby(["protocol", "r"])},
             "r1_by_gamma_limit": {b: [float(boxes.loc[(q, "refined"), f"{b}x1"]) for q in counts.index] for b in ("4", "8", "16")},
             "noisy": {b: {int(r): [float(noisy.success.get((q, b, r), np.nan)) for q in counts.index] for r in (1, 2, 3)} for b in BACKENDS},
             "r3_below_r2_under_noise": [int((real[3] < real[2]).sum()), len(real)], "r2_above_r1_under_noise": [int((real[2] > real[1]).sum()), len(real)],
             "decoded_feasible": [int(inst.decoded_feasible.sum()), len(inst)],
             "samples_without_a_capacity_violating_pair": {"uniform": [float(uniform.surrogate_feasible[q]) for q in counts.index], "exact": {r: [float(mean.surrogate_feasible[(q, "full_range", r)]) for q in counts.index] for r in (1, 2, 3)},
                                                           "device noise models, smallest and largest mean": [float(real_ok.min()), float(real_ok.max())]},
             "uniform_draws_with_optimum": {int(q): [int((g.best_cost - g.optimum).abs().lt(1e-9).sum()), len(g)] for q, g in draws.groupby("qubits")},
             "uniform_2048_at_least_once": [float(1 - (1 - uniform.success[q]) ** CFG["shots"]) for q in counts.index],
             "archived_pairs_matched": [len(same), len(archived)], "archived_largest_difference": float((same.success - same.exact_p_optimum_per_shot).abs().max())}
    (OUT / "E10_facts.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
    print(json.dumps(facts, indent=1))

    pct = lambda v, d=1: num(100 * v, d)
    body = []
    for q in counts.index:
        c = counts.loc[q]
        cells = [str(q), f"{c.problems} ({c.instances})", pct(uniform.success[q], 2)]
        cells += [pct(mean.success[(q, "first_submission", r)], 2 if q > 4 and r == 1 else 1) for r in (1, 2, 3)]
        cells += [pct(mean.success[(q, "full_range", r)]) for r in (1, 2, 3)]
        cells += [num(uniform.normalised_gap[q], 3), *(num(mean.normalised_gap[(q, "full_range", r)], 3) for r in (1, 2, 3))]
        body.append(" & ".join(cells) + r" \\")
    table("tab_qaoa_depth",
          "Compact QAOA without noise: exact probability of sampling the optimum of the surrogate, and normalized gap of the expected cost (0: optimum, 1: worst state). Means over distinct problems; instances with the same coefficients are counted once. "
          "Restricted range: procedure of the initial analysis, with $\\beta\\in[0,\\pi/2]$ and $\\gamma\\in[0,2\\pi]$ at $r=1$. Extended range: the same multi-start search for every number of layers, from starts with $\\beta$ in its whole period $[0,\\pi]$ and $\\gamma\\in[0,4\\pi]$.",
          "tab:qaoa-compact", "rrrrrrrrrrrrr",
          [r"& Problems & \multicolumn{7}{c}{Success probability (\%)} & \multicolumn{4}{c}{Normalized gap} \\", r"\cmidrule(lr){3-9}\cmidrule(lr){10-13}",
           r"& & & \multicolumn{3}{c}{Restricted range} & \multicolumn{3}{c}{Extended range} & & \multicolumn{3}{c}{Extended range} \\", r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){11-13}",
           r"Qubits & (instances) & Uniform & $r=1$ & $r=2$ & $r=3$ & $r=1$ & $r=2$ & $r=3$ & Uniform & $r=1$ & $r=2$ & $r=3$ \\"], body)

    body = []
    for q in counts.index:
        for r in (1, 2, 3):
            cells = [str(q) if r == 1 else "", str(r), pct(uniform.success[q], 2) if r == 1 else ""]
            for b in BACKENDS:
                cells.append(pct(noisy.success[(q, b, r)]) if (q, b, r) in noisy.index else "--")
            depth = [noisy.transpiled_depth.get((q, b, r)) for b in BACKENDS[1:5] if (q, b, r) in noisy.index]
            gates = [noisy.two_qubit_gates.get((q, b, r)) for b in BACKENDS[1:5] if (q, b, r) in noisy.index]
            cells += [f"{min(depth):.0f}--{max(depth):.0f}", f"{min(gates):.0f}--{max(gates):.0f}" if max(gates) - min(gates) > 0.5 else f"{max(gates):.0f}"]
            body.append(" & ".join(cells) + r" \\")
    table("tab_qaoa_noise",
          "Compact QAOA with noise models of Qiskit fake backends: sampled probability of the optimum (\\%), extended-range angles, 2048 shots, mean of three seeds and then over distinct problems. Depth and two-qubit gates are those of the transpiled circuits on the first four backends. "
          "The Kyoto snapshot reports a two-qubit error of 1 on its couplers, so it serves as a control with extreme noise. --: the circuit does not fit the seven qubits of Jakarta.",
          "tab:qaoa-noise", "rrrrrrrrrrr",
          [r"Qubits & $r$ & Uniform & " + " & ".join(SHORT[b] for b in BACKENDS[:-1]) + r" & Kyoto (control) & Depth & 2-qubit gates \\"], body, sep=4)

    shade = {1: "plotBlue!45", 2: "plotBlue!75", 3: "plotBlue!75!black"}
    marks = {1: "square*", 2: "*", 3: "triangle*"}
    xy = lambda series: " ".join(f"({q},{100 * v:.4g})" for q, v in series.items())
    lines = [rf"\addplot[{shade[r]},mark={marks[r]},thick,mark size=1.9pt] coordinates {{{xy(mean.success.xs(('full_range', r), level=('protocol', 'r')))}}};" for r in (3, 2, 1)]
    lines += [rf"\addplot[plotOrange,mark=x,thick,densely dashed,mark options={{solid}},mark size=2.2pt] coordinates {{{xy(mean.success.xs(('first_submission', 1), level=('protocol', 'r')))}}};",
              rf"\addplot[plotGray,mark=none,thick,dotted] coordinates {{{xy(uniform.success)}}};"]
    style = {"ideal": "black,mark=o", "FakeGuadalupeV2": "plotGreen,mark=diamond*", "FakeSherbrooke": "plotBlue,mark=square*", "FakeBrisbane": "plotOrange,mark=triangle*", "FakeKyoto": "plotRed,mark=x"}
    noise = []
    for b, sty in style.items():
        pts = " ".join(f"({r},{100 * noisy.success[(8, b, r)]:.4g})" for r in (1, 2, 3))
        noise.append(rf"\addplot[{sty},thick,mark size=1.9pt] coordinates {{{pts}}};")
    level = 100 * uniform.success[8]
    noise.append(rf"\addplot[plotGray,mark=none,thick,dotted] coordinates {{(1,{level:.4g}) (3,{level:.4g})}};")
    write("fig_qaoa_depth", r"""\begin{tikzpicture}
\begin{groupplot}[
group style={group size=2 by 1,horizontal sep=1.7cm},
academicPlot,
width=0.48\textwidth,height=0.29\textheight,
ymode=log,ymin=0.03,ymax=150,ytick={0.1,1,10,100},yticklabels={0.1,1,10,100},minor tick style={draw=none},
legend style={at={(0.5,-0.30)},anchor=north,legend columns=2},
]
\nextgroupplot[title={(a) Noise-free, mean over problems},xlabel={Qubits},ylabel={Success probability (\%)},xtick={2,4,6,8}]
""" + "\n".join(lines) + r"""
\legend{$r=3$,$r=2$,$r=1$,$r=1$ (restricted),Uniform sampling}
\nextgroupplot[title={(b) Eight qubits, by backend},xlabel={Ansatz layers $r$},xtick={1,2,3}]
""" + "\n".join(noise) + r"""
\legend{Ideal,Guadalupe,Sherbrooke,Brisbane,Kyoto (control),Uniform sampling}
\end{groupplot}
\end{tikzpicture}""")
