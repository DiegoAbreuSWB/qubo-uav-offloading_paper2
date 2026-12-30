"""Generate every manuscript table as a LaTeX fragment directly from the
data/ and outputs/ CSVs, instead of hand-typed numbers in main.tex. Run
after any experiment rerun; main.tex \\input{}s these fragments, so a
stale number cannot silently survive a data change.

    .venv_qiskit\\Scripts\\python.exe generate_manuscript_tables.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
TABLES_DIR = OUTPUTS / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

SCENARIO_LABELS = {
    "tiny_exact": "Tiny", "small_medium": "Small-M", "small_high": "Small-H",
    "medium_high": "Medium-H", "larger_high": "Large-H",
    "multi_edge_medium": "ME-M", "multi_edge_high": "ME-H",
    "overload_small": "Overload-S", "overload_medium": "Overload-M", "overload_multiedge": "Overload-ME",
    "cloud_relief_small": "Cloud-S", "cloud_relief_medium": "Cloud-M", "cloud_relief_multiedge": "Cloud-ME",
}
MAIN_ORDER = ["tiny_exact", "small_medium", "small_high", "medium_high", "larger_high", "multi_edge_medium", "multi_edge_high"]
OVERLOAD_ORDER = ["overload_small", "overload_medium", "overload_multiedge"]
CLOUD_ORDER = ["cloud_relief_small", "cloud_relief_medium", "cloud_relief_multiedge"]
METHOD_ORDER = ["Greedy arrival", "Greedy cost", "EDF", "Priority-aware", "Local search", "Classical SA unrestricted", "QUBO feasible annealing"]
METHOD_SHORT = {
    "Greedy arrival": "Arrival", "Greedy cost": "Cost", "EDF": "EDF", "Priority-aware": "Priority",
    "Local search": "Local", "Classical SA unrestricted": "SA", "QUBO feasible annealing": "QUBO",
}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")


def pct(value) -> str:
    return f"{float(value) * 100:.1f}\\%" if value not in ("", None) else "--"


def pctv(value) -> str:  # value already a percentage number, not a fraction
    return f"{float(value):.2f}\\%" if value not in ("", None) else "--"


# ---------------------------------------------------------------------------
# Table 1: scenario matrix + real QUBO scale (assignment vs. total, Fase 4 fix)
# ---------------------------------------------------------------------------
def table_scenarios() -> None:
    scale = {r["scenario"]: r for r in read_csv(DATA / "qubo_scale.csv")}
    configs = {r["config"]: r for r in read_csv(OUTPUTS / "article_extended_qubo" / "extended_config_summary.csv")}
    label_to_key = {v: k for k, v in SCENARIO_LABELS.items()}
    rows = []
    for key in MAIN_ORDER:
        label = SCENARIO_LABELS[key]
        s = scale[label]
        c = configs[key]
        rows.append(
            f"{label} & {s['tasks']} & {s['critical']} & {s['slots']} & {s['edges']} & {s['edge_capacity']} & "
            f"{s['n_assignment']} & {s['n_slack_total']} & {s['n_qubo_total']} & {s['quadratic_terms_nonzero']} & "
            f"{float(c['runtime_mean_s']):.3f} & {c['runs']} \\\\"
        )
    body = (
        "\\begin{tabular}{lrrrrrrrrrrr}\n\\toprule\n"
        "Scenario & Tasks & Critical & Slots & Edges & Edge cap. & Assignment vars. & Slack vars. & "
        "Total QUBO vars. & Quadratic terms & Runtime (s) & Seeds \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write(TABLES_DIR / "tab_scenarios.tex", body)


# ---------------------------------------------------------------------------
# Table 2: QUBO performance across scenarios
# ---------------------------------------------------------------------------
def table_qubo_results() -> None:
    configs = {r["config"]: r for r in read_csv(OUTPUTS / "article_extended_qubo" / "extended_config_summary.csv")}
    rows = []
    for key in MAIN_ORDER:
        label = SCENARIO_LABELS[key]
        c = configs[key]
        edge, local, cloud = float(c["edge_tasks_mean"]), float(c["local_tasks_mean"]), float(c["cloud_tasks_mean"])
        rows.append(
            f"{label} & {float(c['qubo_cost_mean']):.2f} & {float(c['qubo_deadline_mean']):.0f} & "
            f"{float(c['improvement_vs_arrival_mean_pct']):.2f}\\% & $\\pm${float(c['improvement_vs_arrival_ci95_pct']):.2f} & "
            f"{float(c['improvement_vs_best_greedy_mean_pct']):.2f}\\% & $\\pm${float(c['improvement_vs_best_greedy_ci95_pct']):.2f} & "
            f"{float(c['positive_gain_rate_vs_best_greedy']) * 100:.0f}\\% & {edge:.2f}/{local:.2f}/{cloud:.2f} \\\\"
        )
    body = (
        "\\begin{tabular}{lrrrrrrrr}\n\\toprule\n"
        "Scenario & Cost & Deadline succ. & Gain vs. arrival & CI & Gain vs. best greedy & CI & Pos. gain rate & Edge/Local/Cloud \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write(TABLES_DIR / "tab_qubo_results.tex", body)


# ---------------------------------------------------------------------------
# Table 3: method costs mean +/- std
# ---------------------------------------------------------------------------
def table_method_costs() -> None:
    rows_by_scenario: dict[str, dict[str, str]] = {}
    for r in read_csv(DATA / "method_cost_mean_std.csv"):
        rows_by_scenario.setdefault(r["scenario"], {})[r["method"]] = f"{float(r['mean_cost']):.2f} $\\pm$ {float(r['std_cost']):.2f}"
    lines = []
    for key in MAIN_ORDER:
        label = SCENARIO_LABELS[key]
        vals = rows_by_scenario[key]
        cells = " & ".join(vals[m] for m in METHOD_ORDER)
        lines.append(f"{label} & {cells} \\\\")
    body = (
        "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
        "Scenario & Arrival & Cost & EDF & Priority & Local & SA & QUBO \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write(TABLES_DIR / "tab_method_costs.tex", body)


# ---------------------------------------------------------------------------
# Table 4: paired statistical tests, QUBO vs SA and QUBO vs Local
# ---------------------------------------------------------------------------
def table_paired_stats() -> None:
    rows = read_csv(DATA / "statistical_tests.csv")
    by_key = {(r["scenario"], r["comparison"]): r for r in rows}
    lines = []
    for key in MAIN_ORDER:
        label = SCENARIO_LABELS[key]
        for comparison, short in (("QUBO vs Classical SA unrestricted", "SA"), ("QUBO vs Local search", "Local")):
            r = by_key.get((key, comparison))
            if r is None:
                continue
            p_holm = float(r["wilcoxon_p_corrected"])
            p_str = "$<10^{-3}$" if p_holm < 1e-3 else f"{p_holm:.3f}"
            outcome = r["winner"]
            outcome_short = {"Tie/near-tie": "Tie", "QUBO significantly better": "Q+", "Baseline significantly better": "B+"}.get(outcome, "NS" if "No" in outcome or "significant" not in outcome else outcome)
            if outcome not in ("Tie/near-tie", "QUBO significantly better", "Baseline significantly better"):
                outcome_short = "NS"
            lines.append(
                f"{label} & {short} & {float(r['mean_cost_qubo']):.2f} $\\pm$ {float(r['std_cost_qubo']):.2f} & "
                f"{float(r['mean_cost_baseline']):.2f} $\\pm$ {float(r['std_cost_baseline']):.2f} & "
                f"{float(r['mean_diff_qubo_minus_baseline']):.2f} [{float(r['ci95_low']):.2f}, {float(r['ci95_high']):.2f}] & "
                f"{p_str} & {float(r['effect_size']):.3f} & {outcome_short} \\\\"
            )
    body = (
        "\\begin{tabular}{llrrrrrr}\n\\toprule\n"
        "Scenario & Baseline & QUBO cost & Baseline cost & $\\Delta$ [95\\% CI] & $p_{\\mathrm{Holm}}$ & Effect & Outcome \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write(TABLES_DIR / "tab_paired_stats.tex", body)


# ---------------------------------------------------------------------------
# Table 5: exact validation (Tiny/Small-M/Small-H)
# ---------------------------------------------------------------------------
def table_exact_validation() -> None:
    exact = {(r["scenario"], r["method"]): r for r in read_csv(DATA / "exact_validation_aggregate.csv")}
    milp = {r["scenario"]: r for r in read_csv(DATA / "milp_validation_aggregate.csv") if r["milp_solver"] == "SciPy HiGHS MILP"}
    lines = []
    for key in ("tiny_exact", "small_medium", "small_high"):
        label = SCENARIO_LABELS[key]
        m = milp[key]
        cells = []
        for method_key, short in (("QUBO feasible annealing", "QUBO"), ("Classical SA unrestricted", "SA"), ("Local search", "Local"), ("Priority-aware", "Priority")):
            e = exact[(key, method_key)]
            cells.append(f"{float(e['mean_gap_pct']):.3f}\\% / {float(e['optimal_match_rate']) * 100:.1f}\\%")
        lines.append(
            f"{label} & {m['n_optimal']}/{m['n']} & {float(m['branch_bound_agreement_rate']) * 100:.1f}\\% & "
            f"{float(m['mean_runtime_milp_s']):.4f} & " + " & ".join(cells) + " \\\\"
        )
    body = (
        "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
        "Scenario & MILP opt. & Agreement & MILP time (s) & QUBO gap/match & SA gap/match & Local gap/match & Priority gap/match \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write(TABLES_DIR / "tab_exact_validation.tex", body)


# ---------------------------------------------------------------------------
# Table 6: overload criticality
# ---------------------------------------------------------------------------
def table_overload() -> None:
    rows = read_csv(DATA / "overload_scenarios_summary.csv")
    by_key = {(r["scenario"], r["method"]): r for r in rows}
    lines = []
    for key in OVERLOAD_ORDER:
        label = SCENARIO_LABELS[key]
        for method in METHOD_ORDER:
            if method == "Greedy cost":
                continue  # keep the table the same width as before (Arrival, EDF, Priority, Local, SA, QUBO)
            r = by_key.get((key, method))
            if r is None:
                continue
            short = METHOD_SHORT[method]
            lines.append(
                f"{label} & {short} & {float(r['deadline_success_all_mean']) * 100:.1f}\\% & "
                f"{float(r['deadline_success_critical_mean']) * 100:.1f}\\% & "
                f"{float(r['priority_weighted_tardiness_mean']):.2f} & "
                f"{float(r['critical_edge_assignment_rate_mean']) * 100:.1f}\\% \\\\"
            )
    body = (
        "\\begin{tabular}{llrrrr}\n\\toprule\n"
        "Scenario & Method & Deadline all & Deadline critical & Weighted tardiness & Critical edge rate \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write(TABLES_DIR / "tab_overload.tex", body)


# ---------------------------------------------------------------------------
# Table 7: cloud relief
# ---------------------------------------------------------------------------
def table_cloud_relief() -> None:
    rows = read_csv(DATA / "cloud_relief_summary.csv")
    by_key = {(r["scenario"], r["method"]): r for r in rows}
    lines = []
    for key in CLOUD_ORDER:
        label = SCENARIO_LABELS[key]
        for method in METHOD_ORDER:
            r = by_key.get((key, method))
            if r is None:
                continue
            short = METHOD_SHORT[method]
            lines.append(
                f"{label} & {short} & {float(r['cost_mean']):.2f} & {float(r['edge_task_share_mean']) * 100:.1f}\\% & "
                f"{float(r['local_task_share_mean']) * 100:.1f}\\% & {float(r['cloud_task_share_mean']) * 100:.1f}\\% & "
                f"{float(r['critical_edge_assignment_rate_mean']) * 100:.1f}\\% & {float(r['critical_cloud_assignment_rate_mean']) * 100:.1f}\\% \\\\"
            )
    body = (
        "\\begin{tabular}{llrrrrrr}\n\\toprule\n"
        "Scenario & Method & Cost & Edge & Local & Cloud & Critical-edge & Critical-cloud \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write(TABLES_DIR / "tab_cloud_relief.tex", body)


# ---------------------------------------------------------------------------
# Table 8: parametric fake-backend noise stress test, using the same
# "ideal_qubo" reference as exp.simulated_annealing's QUBO-labeled call.
# ---------------------------------------------------------------------------
PROFILE_LABELS = {
    "ibm_fake_sherbrooke_127_like_medium_noise": "Sherbrooke-127 med.",
    "ibm_fake_osprey_433_like_high_noise": "Osprey-433 high",
}


def table_param_noise() -> None:
    rows = read_csv(OUTPUTS / "fake_backend_noise" / "noisy_backend_summary.csv")
    by_key = {(r["config"], r["profile"]): r for r in rows}
    lines = []
    for key in ("tiny_exact", "small_medium", "small_high", "medium_high", "multi_edge_medium"):  # as in the original table
        label = SCENARIO_LABELS[key]
        for profile, short in PROFILE_LABELS.items():
            r = by_key.get((key, profile))
            if r is None:
                continue
            if int(r["runs"]) == 0:
                lines.append(f"{label} & {short} & {r['runs']} & {r['skipped_runs']} & {float(r['required_logical_qubits_mean']):.0f} & -- & -- & -- & -- \\\\")
                continue
            lines.append(
                f"{label} & {short} & {r['runs']} & {r['skipped_runs']} & {float(r['required_logical_qubits_mean']):.0f} & "
                f"{float(r['task_error_probability_mean']):.3f} & {float(r['raw_feasible_rate_mean']) * 100:.2f}\\% & "
                f"{float(r['best_shot_feasible_rate']) * 100:.2f}\\% & {float(r['best_shot_ideal_match_rate']) * 100:.2f}\\% \\\\"
            )
    body = (
        "\\begin{tabular}{llrrrrrrr}\n\\toprule\n"
        "Scenario & Noise profile & Runs & Skipped & Logical vars. & Task error & Raw feasible & Best feasible & Ideal match \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write(TABLES_DIR / "tab_param_noise.tex", body)


# ---------------------------------------------------------------------------
# Table 9: four-qubit sanity check, WITH real derivation + random baseline
# ---------------------------------------------------------------------------
def table_qaoa_sanity() -> None:
    import compact_conflict_qubo as cqb
    import run_qiskit_conflict_sanity_check as sanity

    rows = read_csv(OUTPUTS / "qiskit_conflict_sanity_check" / "conflict_sanity_check_summary.csv")
    qubo = sanity.build_instance_qubo()
    costs = cqb.all_costs(qubo)
    _, optimum_cost = min(costs.items(), key=lambda kv: kv[1])
    degeneracy = sum(1 for c in costs.values() if abs(c - optimum_cost) < 1e-9)
    random_p = degeneracy / (2**qubo.qubits)

    lines = []
    for r in rows:
        backend = r["backend"].replace("_", "\\_")
        qubits = r["backend_qubits"] or "--"
        lines.append(f"{backend} & {qubits} & {r['depth']} & {float(r['best_cost']):.0f} & {pctv(float(r['success_probability']) * 100)} \\\\")
    body = (
        f"% Random baseline for this {qubo.qubits}-qubit instance (degeneracy {degeneracy}): {random_p*100:.2f}\\% per shot.\n"
        "\\begin{tabular}{lrrrr}\n\\toprule\n"
        "Backend & Qubits & Depth & Best cost & Success \\\\\n\\midrule\n"
        + "\n".join(lines) + f"\nRandom baseline & -- & -- & -- & {random_p*100:.2f}\\% \\\\"
        "\n\\bottomrule\n\\end{tabular}\n"
    )
    write(TABLES_DIR / "tab_qaoa_sanity.tex", body)


# ---------------------------------------------------------------------------
# Table 10: compact QAOA battery, with the random baseline
# ---------------------------------------------------------------------------
def table_qaoa_compact() -> None:
    rows = read_csv(OUTPUTS / "qiskit_compact_conflict_battery" / "compact_conflict_depth_details.csv")
    by_qp = {}
    for r in rows:
        by_qp.setdefault((int(r["qubits"]), int(r["depth_p"])), []).append(r)

    def mean_field(group, field):
        vals = [float(r[field]) for r in group if r.get(field) not in (None, "")]
        return sum(vals) / len(vals) if vals else None

    lines = []
    for (qubits, p), group in sorted(by_qp.items()):
        ideal = [r for r in group if r["backend"] == "AerSimulator_ideal"]
        exact_p = mean_field(ideal, "exact_p_optimum_per_shot")
        random_p = mean_field(ideal, "random_baseline_p_optimum_per_shot_uniform")
        gap = mean_field(ideal, "exact_normalized_optimality_gap")
        sampled = mean_field(ideal, "sampled_success_probability")
        lines.append(
            f"{qubits} & {p} & {pct(exact_p)} & {pct(random_p)} & {pct(sampled) if sampled is not None else '--'} & {gap:.4f} \\\\"
        )
    body = (
        "\\begin{tabular}{rrrrrr}\n\\toprule\n"
        "Qubits & Depth $p$ & Exact success (statevector) & Random baseline & Sampled success (2048 shots, ideal) & Normalized gap \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write(TABLES_DIR / "tab_qaoa_compact.tex", body)


# ---------------------------------------------------------------------------
# Table 11: N=25..1000 scalability sweep. Aggregated directly
# from the per-seed rows in outputs/scalability/scalability_details.csv so
# the table and the fig_scalability_* figures below cannot drift apart.
# ---------------------------------------------------------------------------
def table_scalability_sweep() -> None:
    rows = read_csv(OUTPUTS / "scalability" / "scalability_details.csv")
    by_n: dict[int, list[dict]] = {}
    for r in rows:
        by_n.setdefault(int(r["tasks"]), []).append(r)

    def mean(group, field):
        vals = [float(r[field]) for r in group]
        return sum(vals) / len(vals)

    def rate(group, field):
        return sum(1 for r in group if r[field] == "True") / len(group)

    lines = []
    for n in sorted(by_n):
        group = by_n[n]
        qubo_rt = mean(group, "qubo_runtime_s")
        sa_rt = mean(group, "sa_runtime_s")
        lines.append(
            f"{n} & {mean(group, 'n_qubo_total'):.0f} & {mean(group, 'quadratic_terms_nonzero'):.0f} & "
            f"{mean(group, 'density') * 100:.2f}\\% & {qubo_rt:.2f} & {sa_rt:.2f} & {qubo_rt / sa_rt:.2f}$\\times$ & "
            f"{rate(group, 'qubo_feasible') * 100:.0f}\\% & {mean(group, 'qubo_gain_vs_arrival_pct'):.1f}\\% \\\\"
        )
    body = (
        "\\begin{tabular}{rrrrrrrrr}\n\\toprule\n"
        "$N$ & Total QUBO vars. & Quadratic terms & Density & QUBO time (s) & SA time (s) & Ratio & Feasible & Gain vs. arrival \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write(TABLES_DIR / "tab_scalability_sweep.tex", body)


# ---------------------------------------------------------------------------
# Figures: the 5 that additional_experiments.py's own write_tex_figures()
# does not touch.
# ---------------------------------------------------------------------------
FIGURES_OUT = OUTPUTS / "figures"


def coords(pairs) -> str:
    return " ".join(f"({label},{value:.4f})" for label, value in pairs)


def fig_performance_summary() -> None:
    configs = {r["config"]: r for r in read_csv(OUTPUTS / "article_extended_qubo" / "extended_config_summary.csv")}
    arrival = [(SCENARIO_LABELS[k], float(configs[k]["improvement_vs_arrival_mean_pct"])) for k in MAIN_ORDER]
    best = [(SCENARIO_LABELS[k], float(configs[k]["improvement_vs_best_greedy_mean_pct"])) for k in MAIN_ORDER]
    ymax_a = max(v for _, v in arrival) + 8
    ymax_b = max(max(v for _, v in best) + 2, 5)
    body = f"""\\begin{{minipage}}{{0.49\\textwidth}}
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[
academicPlot,
width=\\linewidth,
height=0.27\\textheight,
symbolic x coords={{Tiny,Small-M,Small-H,Medium-H,Large-H,ME-M,ME-H}},
xtick=data,
x tick label style={{rotate=35,anchor=east,font=\\scriptsize}},
ylabel={{Improvement (\\%)}},
ymin=0,
ymax={ymax_a:.0f},
title={{(a) Gain over arrival-order greedy}},
]
\\addplot+[plotBlue,thick,mark=*,mark size=1.7pt] coordinates {{{coords(arrival)}}};
\\end{{axis}}
\\end{{tikzpicture}}
\\end{{minipage}}\\hfill
\\begin{{minipage}}{{0.49\\textwidth}}
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[
academicPlot,
width=\\linewidth,
height=0.27\\textheight,
symbolic x coords={{Tiny,Small-M,Small-H,Medium-H,Large-H,ME-M,ME-H}},
xtick=data,
x tick label style={{rotate=35,anchor=east,font=\\scriptsize}},
ylabel={{Improvement (\\%)}},
ymin=0,
ymax={ymax_b:.0f},
title={{(b) Gain over best greedy baseline}},
]
\\addplot+[plotRed,thick,mark=square*,mark size=1.7pt] coordinates {{{coords(best)}}};
\\end{{axis}}
\\end{{tikzpicture}}
\\end{{minipage}}
"""
    write(FIGURES_OUT / "fig_performance_summary.tex", body)


def fig_cost_ratio() -> None:
    rows_by_scenario: dict[str, dict[str, float]] = {}
    for r in read_csv(DATA / "method_cost_mean_std.csv"):
        rows_by_scenario.setdefault(r["scenario"], {})[r["method"]] = float(r["mean_cost"])
    series = {m: [] for m in METHOD_ORDER if m != "QUBO feasible annealing"}
    for k in MAIN_ORDER:
        label = SCENARIO_LABELS[k]
        qubo_cost = rows_by_scenario[k]["QUBO feasible annealing"]
        for m in series:
            series[m].append((label, rows_by_scenario[k][m] / qubo_cost if qubo_cost else 1.0))
    colors = ["plotGray", "plotOrange", "plotGreen", "plotRed", "plotBlue"]
    plots = "\n".join(
        f"\\addplot+[{colors[i % len(colors)]},thick,mark=*,mark size=1.4pt] coordinates {{{coords(series[m])}}};\n\\addlegendentry{{{METHOD_SHORT[m]}}}"
        for i, m in enumerate(series)
    )
    body = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[
academicPlot,
width=\\linewidth, height=6.4cm,
symbolic x coords={{Tiny,Small-M,Small-H,Medium-H,Large-H,ME-M,ME-H}},
xtick=data,
x tick label style={{rotate=35,anchor=east,font=\\scriptsize}},
ylabel={{Cost ratio (method / QUBO)}},
legend pos=outer north east,
]
{plots}
\\addplot+[black,dashed,no marks] coordinates {{(Tiny,1) (ME-H,1)}};
\\end{{axis}}
\\end{{tikzpicture}}
"""
    write(FIGURES_OUT / "fig_cost_ratio.tex", body)


def fig_resource_scalability() -> None:
    configs = {r["config"]: r for r in read_csv(OUTPUTS / "article_extended_qubo" / "extended_config_summary.csv")}
    scale = {r["scenario"]: r for r in read_csv(DATA / "qubo_scale.csv")}
    edge = []
    local = []
    for k in MAIN_ORDER:
        label = SCENARIO_LABELS[k]
        c = configs[k]
        total = float(c["edge_tasks_mean"]) + float(c["local_tasks_mean"]) + float(c["cloud_tasks_mean"])
        edge.append((label, 100.0 * float(c["edge_tasks_mean"]) / total if total else 0.0))
        local.append((label, 100.0 * float(c["local_tasks_mean"]) / total if total else 0.0))
    assign_vars = [(SCENARIO_LABELS[k], float(scale[SCENARIO_LABELS[k]]["n_assignment"])) for k in MAIN_ORDER]
    total_vars = [(SCENARIO_LABELS[k], float(scale[SCENARIO_LABELS[k]]["n_qubo_total"])) for k in MAIN_ORDER]
    quad_terms = [(SCENARIO_LABELS[k], float(scale[SCENARIO_LABELS[k]]["quadratic_terms_nonzero"])) for k in MAIN_ORDER]
    body = f"""\\begin{{minipage}}{{0.49\\textwidth}}
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[
academicPlot,
width=\\linewidth,
height=0.29\\textheight,
ybar stacked,
bar width=6pt,
symbolic x coords={{Tiny,Small-M,Small-H,Medium-H,Large-H,ME-M,ME-H}},
xtick=data,
x tick label style={{rotate=35,anchor=east,font=\\scriptsize}},
ylabel={{Task share (\\%)}},
ymin=0,
ymax=105,
title={{(a) QUBO resource allocation}},
legend columns=2,
legend style={{at={{(0.5,-0.25)}},anchor=north,font=\\scriptsize,draw=none}},
]
\\addplot+[ybar,fill=plotBlue!75,draw=plotBlue] coordinates {{{coords(edge)}}};
\\addplot+[ybar,fill=plotOrange!70,draw=plotOrange] coordinates {{{coords(local)}}};
\\legend{{Edge,Local}}
\\end{{axis}}
\\end{{tikzpicture}}
\\end{{minipage}}\\hfill
\\begin{{minipage}}{{0.49\\textwidth}}
\\centering
\\begin{{tikzpicture}}
\\begin{{semilogyaxis}}[
academicPlot,
width=\\linewidth,
height=0.29\\textheight,
symbolic x coords={{Tiny,Small-M,Small-H,Medium-H,Large-H,ME-M,ME-H}},
xtick=data,
x tick label style={{rotate=35,anchor=east,font=\\scriptsize}},
ylabel={{Count, log scale}},
ymin=30,
title={{(b) QUBO size (assignment vs. total vs. quadratic terms)}},
legend columns=1,
legend style={{at={{(0.5,-0.32)}},anchor=north,font=\\scriptsize,draw=none}},
]
\\addplot+[plotGreen,thick,mark=*,mark size=1.6pt] coordinates {{{coords(assign_vars)}}};
\\addplot+[plotBlue,thick,mark=triangle*,mark size=1.8pt] coordinates {{{coords(total_vars)}}};
\\addplot+[plotGray,thick,mark=square*,mark size=1.6pt] coordinates {{{coords(quad_terms)}}};
\\legend{{Assignment vars.,Total QUBO vars.,Quadratic terms}}
\\end{{semilogyaxis}}
\\end{{tikzpicture}}
\\end{{minipage}}
"""
    write(FIGURES_OUT / "fig_resource_scalability.tex", body)


def fig_scalability_sweep() -> None:
    rows = read_csv(OUTPUTS / "scalability" / "scalability_details.csv")
    by_n: dict[int, list[dict]] = {}
    for r in rows:
        by_n.setdefault(int(r["tasks"]), []).append(r)

    def mean(group, field):
        vals = [float(r[field]) for r in group]
        return sum(vals) / len(vals)

    ns = sorted(by_n)
    qubo_rt = [(n, mean(by_n[n], "qubo_runtime_s")) for n in ns]
    sa_rt = [(n, mean(by_n[n], "sa_runtime_s")) for n in ns]
    greedy_rt = [(n, mean(by_n[n], "greedy_runtime_s")) for n in ns]
    total_vars = [(n, mean(by_n[n], "n_qubo_total")) for n in ns]
    quad_terms = [(n, mean(by_n[n], "quadratic_terms_nonzero")) for n in ns]

    def numcoords(pairs) -> str:
        return " ".join(f"({n},{v:.6f})" for n, v in pairs)

    body = f"""\\begin{{minipage}}{{0.49\\textwidth}}
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[
academicPlot,
width=\\linewidth, height=6.2cm,
xlabel={{Tasks (N)}}, ylabel={{Mean runtime (s)}},
xmode=log, ymode=log,
legend pos=north west,
legend style={{font=\\scriptsize,draw=none}},
]
\\addplot+[plotBlue,thick,mark=*,mark size=1.6pt] coordinates {{{numcoords(qubo_rt)}}};
\\addlegendentry{{QUBO feasible annealing}}
\\addplot+[plotOrange,thick,mark=square*,mark size=1.6pt] coordinates {{{numcoords(sa_rt)}}};
\\addlegendentry{{Classical SA unrestricted}}
\\addplot+[plotGray,thick,mark=triangle*,mark size=1.8pt] coordinates {{{numcoords(greedy_rt)}}};
\\addlegendentry{{Greedy arrival}}
\\end{{axis}}
\\end{{tikzpicture}}
\\end{{minipage}}\\hfill
\\begin{{minipage}}{{0.49\\textwidth}}
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[
academicPlot,
width=\\linewidth, height=6.2cm,
xlabel={{Tasks (N)}}, ylabel={{Count}},
xmode=log, ymode=log,
legend pos=north west,
legend style={{font=\\scriptsize,draw=none}},
]
\\addplot+[plotGreen,thick,mark=*,mark size=1.6pt] coordinates {{{numcoords(total_vars)}}};
\\addlegendentry{{Total QUBO variables}}
\\addplot+[plotRed,thick,mark=square*,mark size=1.6pt] coordinates {{{numcoords(quad_terms)}}};
\\addlegendentry{{Quadratic terms (nonzero)}}
\\end{{axis}}
\\end{{tikzpicture}}
\\end{{minipage}}
"""
    write(FIGURES_OUT / "fig_scalability_sweep.tex", body)


def fig_qaoa_summary() -> None:
    rows = read_csv(OUTPUTS / "qiskit_compact_conflict_battery" / "compact_conflict_depth_details.csv")
    by_qubits_backend: dict[tuple[int, str], list[dict]] = {}
    for r in rows:
        if int(r["depth_p"]) != 1:
            continue  # depth-1-only view, matching the original figure; depth sensitivity has its own table
        by_qubits_backend.setdefault((int(r["qubits"]), r["backend"]), []).append(r)
    qubit_values = sorted({q for q, _ in by_qubits_backend})
    backends = ["AerSimulator_ideal", "FakeJakartaV2", "FakeSherbrooke", "FakeKyoto"]

    def series(field, scale=1.0):
        out = {}
        for backend in backends:
            pts = []
            for q in qubit_values:
                group = by_qubits_backend.get((q, backend))
                if not group:
                    continue
                vals = [float(r[field]) for r in group if r.get(field) not in (None, "")]
                if vals:
                    pts.append((q, scale * sum(vals) / len(vals)))
            out[backend] = pts
        return out

    success = series("sampled_success_probability", 100.0)
    random_baseline = series("random_baseline_p_optimum_per_shot_uniform", 100.0)["AerSimulator_ideal"]
    depth = series("sampled_depth")
    colors = {"AerSimulator_ideal": "plotBlue", "FakeJakartaV2": "plotOrange", "FakeSherbrooke": "plotGreen", "FakeKyoto": "plotRed"}
    marks = {"AerSimulator_ideal": "*", "FakeJakartaV2": "square*", "FakeSherbrooke": "triangle*", "FakeKyoto": "diamond*"}

    def plot_block(data, backend):
        pts = " ".join(f"({q},{v:.4f})" for q, v in data[backend])
        return f"\\addplot+[{colors[backend]},thick,mark={marks[backend]},mark size=1.5pt] coordinates {{{pts}}};\n\\addlegendentry{{{backend.replace('_', ' ')}}}"

    success_plots = "\n".join(plot_block(success, b) for b in backends if success[b])
    random_pts = " ".join(f"({q},{v:.4f})" for q, v in random_baseline)
    depth_plots = "\n".join(plot_block(depth, b) for b in backends if depth[b])

    body = f"""\\begin{{minipage}}{{0.49\\textwidth}}
\\centering
\\begin{{tikzpicture}}
\\begin{{semilogyaxis}}[
academicPlot,
width=\\linewidth, height=0.29\\textheight,
xlabel={{Qubits}}, ylabel={{Success (\\%), log scale}},
title={{(a) $p=1$ success probability vs. random baseline}},
legend columns=1,
legend style={{at={{(0.5,-0.34)}},anchor=north,font=\\scriptsize,draw=none}},
]
{success_plots}
\\addplot+[black,dashed,mark=none,thick] coordinates {{{random_pts}}};
\\addlegendentry{{Uniform random}}
\\end{{semilogyaxis}}
\\end{{tikzpicture}}
\\end{{minipage}}\\hfill
\\begin{{minipage}}{{0.49\\textwidth}}
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[
academicPlot,
width=\\linewidth, height=0.29\\textheight,
xlabel={{Qubits}}, ylabel={{Transpiled depth}},
title={{(b) Transpiled circuit depth ($p=1$)}},
legend columns=1,
legend style={{at={{(0.5,-0.34)}},anchor=north,font=\\scriptsize,draw=none}},
]
{depth_plots}
\\end{{axis}}
\\end{{tikzpicture}}
\\end{{minipage}}
"""
    write(FIGURES_OUT / "fig_qaoa_summary.tex", body)


def fig_noise_feasibility() -> None:
    rows = read_csv(OUTPUTS / "fake_backend_noise" / "noisy_backend_summary.csv")
    by_key = {(r["config"], r["profile"]): r for r in rows}
    profile = "ibm_fake_osprey_433_like_high_noise"  # the profile with data across every scenario size in the original figure
    pts_raw = []
    pts_best = []
    for k in MAIN_ORDER:
        r = by_key.get((k, profile))
        if r is None or int(r["skipped_runs"]) == int(r["runs"]):
            continue
        n_vars = float(r["required_logical_qubits_mean"])
        pts_raw.append((n_vars, 100.0 * float(r["raw_feasible_rate_mean"])))
        pts_best.append((n_vars, 100.0 * float(r["best_shot_feasible_rate"])))
    pts_raw.sort()
    pts_best.sort()
    raw_str = " ".join(f"({n:.1f},{v:.4f})" for n, v in pts_raw)
    best_str = " ".join(f"({n:.1f},{v:.4f})" for n, v in pts_best)
    body = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[
academicPlot,
width=\\linewidth, height=6.4cm,
xlabel={{Required logical qubits}}, ylabel={{Feasible rate (\\%)}},
ymin=0, ymax=105,
legend pos=south west,
]
\\addplot+[plotRed,thick,mark=square*,mark size=1.6pt] coordinates {{{raw_str}}};
\\addlegendentry{{Raw noisy samples}}
\\addplot+[plotBlue,thick,mark=*,mark size=1.6pt] coordinates {{{best_str}}};
\\addlegendentry{{Best-of-shots}}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    write(FIGURES_OUT / "fig_noise_feasibility.tex", body)


def main() -> None:
    table_scenarios()
    table_qubo_results()
    table_method_costs()
    table_paired_stats()
    table_exact_validation()
    table_overload()
    table_cloud_relief()
    table_param_noise()
    table_qaoa_sanity()
    table_qaoa_compact()
    table_scalability_sweep()
    fig_performance_summary()
    fig_cost_ratio()
    fig_resource_scalability()
    fig_scalability_sweep()
    fig_qaoa_summary()
    fig_noise_feasibility()
    print("Done.")


if __name__ == "__main__":
    main()
