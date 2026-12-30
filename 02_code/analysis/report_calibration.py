"""Table with the settings that the calibration seeds fixed for every physical battery.

Usage: python -m analysis.report_calibration
"""

from __future__ import annotations

import json

from analysis.tex import num, table
from uavsched.runner import CONFIGS, load_config

NAMES = {"E04": "Components and uplink", "E06": "Large tasks, several access points", "E06B": "Heterogeneous servers", "E07": "Measured link", "E08": "5G link", "E09": "Cluster trace"}


def span(values) -> str:
    low, high = min(values), max(values)
    return num(low, 1) if round(low, 1) == round(high, 1) else f"{num(low, 1)}--{num(high, 1)}"


if __name__ == "__main__":
    body = []
    for name, label in NAMES.items():
        cfg = load_config(name)
        fixed = json.loads((CONFIGS / f"{name}.calibration.json").read_text(encoding="utf-8"))
        ratio = json.loads((CONFIGS / f"{name}.time_ratio.json").read_text(encoding="utf-8"))
        budgets = sorted({c.get("solver", {}).get("proposals_per_task", cfg["solver"]["proposals_per_task"]) for c in cfg["conditions"]})
        usual = max(budgets, key=lambda b: sum(c.get("solver", {}).get("proposals_per_task", cfg["solver"]["proposals_per_task"]) == b for c in cfg["conditions"]))
        cost, t = fixed["mean_cost_relative_to_start"], fixed["t_start"]
        needed = {m: next(float(s) for s, share in fixed["feasible_share_by_scale"].items() if share[m] == 1.0) for m in ("SA", "QFA")}
        body.append(" & ".join([label, str(usual), f"{t:g}", *(num(100 * cost[k][m], 1) for k in ("30", f"{t:g}") for m in ("SA", "QFA")), f"{fixed['penalty_scale']:g}", f"{needed['SA']:g}", f"{needed['QFA']:g}",
                                span(ratio["ratio"].values()), span(ratio["ratio_scan"].values())]) + r" \\")
    table("tab_calibration",
          "Settings of the physical batteries, fixed on calibration seeds that the evaluation does not use. Cost: mean over all conditions of the cost of the output relative to the best greedy schedule from which the search starts (\\%), at the start temperature of the normalized batteries (30) and at the chosen one; these runs used 32 times the base penalty weights, and an infeasible output counts as the greedy schedule. "
          "Penalty scale: chosen value, the same for both methods, and smallest value of the grid at which all outputs of each method are feasible. Time ratio: run time of one QFA proposal divided by that of one SA proposal, smallest and largest median over the conditions, when the proposal is drawn until an option fits (used here) and when all fitting options are listed.",
          "tab:calibration", "lrrrrrrrrrrr",
          [r"& Proposals & Start & \multicolumn{2}{c}{Cost at 30 (\%)} & \multicolumn{2}{c}{Cost at chosen (\%)} & \multicolumn{3}{c}{Penalty scale} & \multicolumn{2}{c}{Time ratio QFA/SA} \\",
           r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
           r"Battery & per task & temperature & SA & QFA & SA & QFA & Chosen & SA & QFA & Drawn & Listed \\"], body, sep=3)
