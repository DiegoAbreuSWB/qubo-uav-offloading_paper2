"""What the calibration rows say about the penalty scale (no evaluation seed is used here).

For every physical battery: share of feasible outputs by scale and method, and, on the instances in which both
annealers are feasible at every scale of a common range, the difference between QFA and SA and the drift of each
method's own cost with the scale.  Shows how much of the QFA-SA difference comes from the weight that SA needs.

Usage: python -m analysis.calibration_report E04 E06 E06B E07 E09
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from uavsched.runner import CONFIGS, ROOT, load_rows


def main(batteries: list[str]) -> None:
    out = []
    for name in batteries:
        chosen = json.loads((CONFIGS / f"{name}.calibration.json").read_text(encoding="utf-8"))
        rows = load_rows(f"{name}_calibration")
        rows = rows[rows.job.str.startswith(f"scale@{chosen['t_start']:g}/")]
        cost = rows.pivot(index=["condition", "seed"], columns=["penalty_scale", "method"], values="cost")
        feasible = rows.pivot(index=["condition", "seed"], columns=["penalty_scale", "method"], values="feasible").astype(bool)
        scales = sorted(rows.penalty_scale.unique())
        # Common range: from the smallest scale at which at least 90% of the pairs are feasible for both methods.
        low = next(s for s in scales if (feasible[s]["SA"] & feasible[s]["QFA"]).mean() >= 0.9)
        kept = [s for s in scales if s >= low]
        both = feasible[[(s, m) for s in kept for m in ("SA", "QFA")]].all(axis=1)
        for s in scales:
            row = {"battery": name, "t_start": chosen["t_start"], "chosen_scale": chosen["penalty_scale"], "scale": s, "outputs_per_method": len(feasible),
                   "feasible_pct_SA": 100 * feasible[s]["SA"].mean(), "feasible_pct_QFA": 100 * feasible[s]["QFA"].mean()}
            if s in kept:
                c = cost[both]
                mean = c.groupby("condition").mean()  # conditions weigh the same
                row.update(common_instances=int(both.sum()), qfa_minus_sa_pct=100 * (mean[s]["QFA"] / mean[s]["SA"] - 1).mean(),
                           sa_against_first_pct=100 * (mean[s]["SA"] / mean[low]["SA"] - 1).mean(), qfa_against_first_pct=100 * (mean[s]["QFA"] / mean[low]["QFA"] - 1).mean())
            out.append(row)
    table = pd.DataFrame(out)
    path = ROOT / "06_analysis" / "calibration_scale.csv"
    table.to_csv(path, index=False)
    pd.set_option("display.width", 220, "display.max_columns", 40)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
