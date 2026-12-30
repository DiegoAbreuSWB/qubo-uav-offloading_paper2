"""E02 analysis: penalty weights of the heuristic and of the explicit QUBO.

Costs and gaps are the original (unpenalised) cost of feasible outputs only.  The
penalised energy is never compared between scales, because the function changes.
No repair step exists in any method, so there is no before/after-repair column.

Usage: python -m analysis.e02
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from uavsched.runner import RUNS, ROOT, load_config, load_rows

OUT = ROOT / "06_analysis"


def runs() -> pd.DataFrame:
    """One row per annealing run, controlled and physical scenarios together."""
    rows = load_rows("E02")
    lists = ["cost", "feasible", "overflow_total", "overflow_sq", "violated_cells", "deadline_critical"]
    flat = rows.explode(lists, ignore_index=True)
    flat = flat.astype({"cost": float, "feasible": bool, "overflow_total": float, "deadline_critical": float})
    flat = flat.rename(columns={"policy": "method"}).assign(source="controlled")
    if (RUNS / "E02_physical" / "jobs.jsonl").exists():
        p = load_rows("E02_physical")
        p = p.assign(split="evaluation", source="active bandwidth", optimum=p.milp_cost, optimum_status=p.milp_status, exchange_bound=np.nan)
        flat = pd.concat([flat, p], ignore_index=True)
    return flat


def summarise(cell: pd.DataFrame) -> pd.Series:
    ok = cell[cell.feasible & (cell.optimum_status == "optimal")]
    gap = (100 * (ok.cost - ok.optimum) / ok.optimum).groupby(ok.seed).mean()
    bad = cell[~cell.feasible]
    return pd.Series({"runs": len(cell), "instances": cell.seed.nunique(), "certified": cell[cell.optimum_status == "optimal"].seed.nunique(), "feasible_pct": 100 * cell.feasible.mean(),
                      "mean_excess_when_violated": bad.overflow_total.mean() if len(bad) else 0.0, "max_excess": bad.overflow_total.max() if len(bad) else 0.0,
                      "instances_in_gap": len(gap), "cost_feasible": ok.cost.mean(), "gap_pct": gap.mean(), "gap_sd": gap.std(ddof=1), "critical_deadline_pct": 100 * cell[cell.feasible].deadline_critical.mean()})


def main() -> None:
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
    OUT.mkdir(exist_ok=True)
    flat = runs()
    table = flat.groupby(["split", "source", "scenario", "method", "scale"], sort=False).apply(summarise, include_groups=False).reset_index()
    table.to_csv(OUT / "E02_penalty_curves.csv", index=False)
    cal = table[table.split == "calibration"]
    chosen = []
    for scenario, cell in cal.groupby("scenario", sort=False):
        share = cell.pivot(index="scale", columns="method", values="feasible_pct").min(axis=1)
        good = [s for s in sorted(share.index) if share[s] == 100]
        ev = table[(table.split == "evaluation") & (table.scenario == scenario)]
        s = good[0] if good else None
        chosen.append({"scenario": scenario, "chosen_scale": s, "evaluation_feasible_pct_SA": ev[(ev.scale == s) & (ev.method == "SA")].feasible_pct.squeeze() if s else np.nan,
                       "evaluation_feasible_pct_QFA": ev[(ev.scale == s) & (ev.method == "QFA")].feasible_pct.squeeze() if s else np.nan})
    pd.DataFrame(chosen).to_csv(OUT / "E02_calibrated_scale.csv", index=False)
    q = load_rows("E00_qubo")
    q = q[q.factor.notna()]
    explicit = q.groupby(["family", "factor"], sort=False).agg(instances=("seed", "nunique"), matches_optimum_pct=("matches_milp", lambda v: 100 * np.mean(v.astype(bool))),
                                                                onehot_violation_pct=("any_onehot_violation", lambda v: 100 * np.mean(v.astype(bool)))).reset_index()
    explicit.to_csv(OUT / "E02_explicit_qubo_weights.csv", index=False)
    print(table[table.split == "evaluation"].drop(columns=["split"]).round(2).to_string(index=False))
    print(pd.DataFrame(chosen).to_string(index=False))
    print(explicit.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
