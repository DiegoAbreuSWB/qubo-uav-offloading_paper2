"""E05 -- robustness results of the first submission: what was kept, how it was verified and what was added.

The published heterogeneous, non-adversarial, overload and cloud-relief results are kept.
Every archived cost was recomputed (E00) and every instance now has a certified optimum,
so the gaps below are new information about the published schedules.  Results of new
configurations are listed apart and never pooled with the published ones.

Usage: python -m analysis.e05   ->   06_analysis/E05_robustness.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.tex import NAMES
from uavsched.runner import ROOT, load_rows

PUBLISHED = ("heterogeneous", "non_adversarial", "overload", "cloud_relief")
METHODS = ["Arrival", "Cost", "EDF", "Priority", "Local", "SA", "QFA"]


def published() -> pd.DataFrame:
    rows = load_rows("E00")
    rows = rows[(rows.type == "scenario") & rows.battery.isin(PUBLISHED)]
    sets = pd.read_csv(ROOT / "06_analysis" / "distinct_instances.csv").set_index("scenario").distinct_task_sets
    out = []
    for (battery, config), g in rows.groupby(["battery", "config"], sort=False):
        first = g.drop_duplicates("seed").set_index("seed")
        heuristics = g[g.method.isin(METHODS) & g.feasible.astype(bool)].merge(first.milp_cost.rename("optimum"), left_on="seed", right_index=True)
        gap = (100 * (heuristics.cost - heuristics.optimum) / heuristics.optimum).groupby(heuristics.method).mean()
        checked = g[g.archived.notna()]
        out.append({"origin": "first submission, recomputed", "battery": battery, "scenario": label(config), "seeds": g.seed.nunique(), "distinct_task_sets": sets[label(config)],
                    "archived_values_compared": len(checked), "largest_difference": float((checked.archived - checked.recomputed).abs().max()), "certified_optima": int((first.milp_status == "optimal").sum()),
                    "optima_confirmed_by_branch_and_bound": int(((first.milp_cost - first.bnb_cost).abs() < 1e-6 * first.milp_cost.abs()).sum()) if "bnb_cost" in first else np.nan,
                    "feasible_pct_QFA": 100 * g[g.method == "QFA"].feasible.astype(bool).mean(), **{f"gap_pct_{m}": gap.get(m, np.nan) for m in METHODS}})
    return pd.DataFrame(out)


def label(config: str) -> str:
    """Name of the scenario in the paper."""
    if config in NAMES:
        return NAMES[config]
    kind, size = config.rsplit("_", 1)
    return {"nonadv": "RANDOM", "uniform": "UNIFORM", "mixed": "MIXED", "cloud_relief": "Cloud"}[kind] + {"small": "-S", "medium": "-M", "multiedge": "-ME"}[size]


def added() -> pd.DataFrame:
    """New runs that answer the same robustness questions, with their own folders."""
    entries = [("E01", "proposal rule under equal conditions; heterogeneous and overload scenarios of the paper, 20 chains per seed"), ("E01_draws", "the same for the six non-adversarial scenarios"),
               ("E02", "penalty scale 0.25-8 on new seeds, heterogeneous and overload scenarios included"), ("E03", "pressure controlled while N grows; groups with uncorrelated order and with heterogeneous durations"),
               ("E06B", "heterogeneous tasks and servers in physical units with a homogeneous control of equal supply"),
               ("E05_preference", "all 22 scenarios and part of the scalability sweep, with and without the preferred edge slot and server of the generators")]
    out = []
    for folder, what in entries:
        rows = load_rows(folder)
        if rows.empty:  # not run yet
            continue
        out.append({"origin": "new configuration", "battery": folder, "scenario": what, "jobs": int(rows.job.nunique())})
    return pd.DataFrame(out)


if __name__ == "__main__":
    table = pd.concat([published(), added()], ignore_index=True)
    table.to_csv(ROOT / "06_analysis" / "E05_robustness.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(table.round(2).to_string(index=False))
