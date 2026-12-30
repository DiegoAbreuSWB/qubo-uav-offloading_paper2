"""Every plotted value of the figures kept from the first submission, recomputed from recorded results.

The costs, deadline rates, tardiness and task shares come from E00 (the published instances solved again), the slack
from the control run of the same instances (E05_preference, arm ``published``), the QUBO sizes and the noise test from
the archived files.  The program replaces the coordinates in the manuscript figures and leaves the drawing unchanged.

Usage: python -m analysis.inherited_figures [--check] [--figures DIR]     (--check changes nothing; exit code 1 if a value differs;
DIR: folder with the figure sources, by default the one of the manuscript project)
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from analysis.tex import NAMES
from uavsched.runner import ROOT, load_rows

FIGURES = ROOT / "08_manuscript" / "clean" / "figures"
HIST = ROOT / "01_audit" / "historical_results"
MAIN = ["tiny_exact", "small_medium", "small_high", "medium_high", "larger_high", "multi_edge_medium", "multi_edge_high"]
OVERLOAD = ["overload_small", "overload_medium", "overload_multiedge"]
CLOUD = {"cloud_relief_small": "Cloud-S", "cloud_relief_medium": "Cloud-M", "cloud_relief_multiedge": "Cloud-ME"}
GREEDY = ["Arrival", "Cost", "EDF", "Priority"]
ALL = GREEDY + ["Local", "SA", "QFA"]
LISTED = re.compile(r"(\\addplot\+?\[[^\]]*\] coordinates \{)([^}]*)(\})")


def series(means: pd.Series, configs, names) -> list[tuple]:
    return [(names[c], float(means[c])) for c in configs]


def expected() -> dict[str, list]:
    """Figure -> one entry per plotted series, in drawing order.  None marks a reference line."""
    e00 = load_rows("E00")
    e00 = e00[e00.type == "scenario"].copy()
    for kind in ("edge", "local", "cloud"):
        e00[f"share_{kind}"] = 100 * e00[f"n_{kind}"] / e00.tasks
    wide = e00.pivot(index=["config", "seed"], columns="method", values="cost")
    cost, best = wide.groupby("config").mean(), wide[GREEDY].min(axis=1)
    gain = lambda reference: (100 * (reference - wide.QFA) / reference).groupby("config").mean()
    optimum = e00.drop_duplicates(["config", "seed"]).set_index(["config", "seed"]).milp_cost
    gap = lambda m: (100 * (wide[m] - optimum) / optimum).groupby("config").mean()
    mean = lambda field: e00.groupby(["config", "method"])[field].mean().unstack()
    slack = load_rows("E05_preference")
    slack = slack[slack.arm == "published"].groupby(["config", "method"]).critical_slack.mean().unstack()
    main = lambda s: series(s, MAIN, NAMES)
    over = lambda s: series(s, OVERLOAD, NAMES)
    size = pd.read_csv(HIST / "data/qubo_scale.csv").set_index("scenario")
    noise = pd.read_csv(HIST / "outputs/fake_backend_noise/noisy_backend_summary.csv")
    noisy = lambda profile: [(q, 100 * r) for q, r, n in noise[noise.profile == profile].sort_values("required_logical_qubits_mean")[["required_logical_qubits_mean", "raw_feasible_rate_mean", "runs"]].itertuples(index=False) if n]
    five = ["Arrival", "EDF", "Priority", "SA", "QFA"]
    high = noisy("ibm_fake_osprey_433_like_high_noise")
    return {
        "fig_performance_summary": [main(gain(wide.Arrival)), main(gain(best))],
        "fig_cost_ratio": [main(cost[m] / cost.QFA) for m in GREEDY + ["SA", "QFA"]],
        "fig_statistical_comparison": [None, *[main(cost.QFA - cost[m]) for m in ("SA", "Local", "Priority")], None, main(cost.QFA - cost.Arrival)],
        "fig_exact_gap": [series(gap(m), MAIN[:3], NAMES) for m in ("QFA", "SA", "Local", "Priority")],
        "fig_priority_weighted_tardiness": [over(mean("weighted_tardiness")[m]) for m in five],
        "fig_overload_deadlines": [over(mean("deadline_critical")[m]) for m in five],
        "fig_deadline_slack_critical": [main(slack[m]) for m in five],
        "fig_critical_edge_assignment": [main(mean("critical_edge")[m]) for m in five],
        "fig_cloud_relief_usage": [[(m, float(mean(f"share_{kind}").loc[c, m])) for m in ALL] for c in CLOUD for kind in ("edge", "local", "cloud")],
        "fig_cloud_relief_cost": [series(cost[m], CLOUD, CLOUD) for m in ALL],
        "fig_resource_scalability": [*[main(mean(f"share_{kind}").QFA) for kind in ("edge", "local")], *[[(NAMES[c], float(size.loc[NAMES[c], column])) for c in MAIN] for column in ("n_qubo_total", "quadratic_terms_nonzero")]],
        "fig_noise_feasibility": [noisy("ibm_fake_sherbrooke_127_like_medium_noise"), high, None],
    }


def points(text: str) -> list[tuple]:
    return [(x, float(y)) for x, y in re.findall(r"\(([^,()]+),([^,()]+)\)", text)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--figures", type=Path, default=FIGURES)
    args = parser.parse_args()
    compared = changed = 0
    for name, wanted in expected().items():
        path = args.figures / f"{name}.tex"
        text = path.read_text(encoding="utf-8")
        plots = list(LISTED.finditer(text))
        if len(plots) != len(wanted):
            raise SystemExit(f"{name}: {len(plots)} series drawn, {len(wanted)} expected")
        out, position = [], 0
        for match, new in zip(plots, wanted):
            body = match.group(2)
            if new is not None:
                old = points(body)
                same_x = [str(a[0]) for a in old] == [str(b[0]) for b in new]
                if not same_x:
                    raise SystemExit(f"{name}: {old} against {new}")
                compared += len(new)
                for (x, a), (_, b) in zip(old, new):
                    if abs(a - b) > 0.5001e-4:
                        changed += 1
                        print(f"{name}: {x}: drawn {a:.4f}, recorded {b:.4f}")
                body = " ".join(f"({x},{y:.4f})" for x, y in new)
            out += [text[position:match.start(2)], body]
            position = match.end(2)
        out.append(text[position:])
        if not args.check:
            path.write_text("".join(out), encoding="utf-8", newline="\n")
    print(f"{compared} plotted values compared, {changed} different" + ("" if args.check else " (figures rewritten)"))
    return 1 if args.check and changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
