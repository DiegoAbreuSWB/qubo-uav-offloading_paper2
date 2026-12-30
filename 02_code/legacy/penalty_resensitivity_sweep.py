"""Penalty-scale sensitivity sweep, covering scale in
{0.25, 0.5, 1, 2, 4, 8} and all three Overload scenarios (S/M/ME), since
simultaneous multi-cell capacity pressure -- Overload's whole point -- is
exactly where the sum-of-squares-per-cell penalty formula (matching
Q_loc/Q_edge in the formal QUBO) most needs checking against.

Methodology matches PENALTY_ANALYSIS.md Part 1.3 (same reference
scenarios, same seed count).

Per-scenario seed offsets use an explicit, reproducible offset table
(small fixed set of 5 scenario names) rather than Python's built-in
hash(), which CPython randomizes between process invocations by default
(PYTHONHASHSEED) -- a hash()-derived offset, and therefore every seed
derived from it, would differ on every independent run of this script.

    .venv_qiskit\\Scripts\\python.exe penalty_resensitivity_sweep.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import additional_experiments as ae
import run_article_extended_experiments as base

SCALES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
SEEDS_PER_SCALE = 30
OUT = Path("data") / "penalty_resensitivity_sweep_round2.csv"

# Explicit, reproducible per-scenario seed offsets -- NOT derived from Python's
# built-in hash() (see module docstring). The 5 names below are exactly the
# fixed set reference_scenarios() returns; adding a scenario without adding
# its offset here is a deliberate KeyError, not a silent fallback.
SCENARIO_SEED_OFFSETS = {
    "tiny_exact": 0,
    "small_high": 1000,
    "overload_small": 2000,
    "overload_medium": 3000,
    "overload_multiedge": 4000,
}


def reference_scenarios() -> list[dict]:
    tiny = next(c for c in base.CONFIGS if c["name"] == "tiny_exact")
    small_h = next(c for c in base.CONFIGS if c["name"] == "small_high")
    return [tiny, small_h, *ae.OVERLOAD_CONFIGS]


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    rows: list[dict] = []
    for base_config in reference_scenarios():
        for scale in SCALES:
            config = dict(base_config)
            config["capacity_penalty_scale"] = scale
            qubo_feasible = 0
            sa_feasible = 0
            qubo_costs: list[float] = []
            sa_costs: list[float] = []
            seed_base = 700_000 + SCENARIO_SEED_OFFSETS[config["name"]]
            for offset in range(SEEDS_PER_SCALE):
                seed = seed_base + offset
                _, _, _, _, results, *_ = ae.run_all_methods(config, seed)
                qubo_r, sa_r = results[ae.QUBO], results[ae.SA]
                if qubo_r["edge_overflow"] == 0 and qubo_r["local_overflow"] == 0:
                    qubo_feasible += 1
                if sa_r["edge_overflow"] == 0 and sa_r["local_overflow"] == 0:
                    sa_feasible += 1
                qubo_costs.append(qubo_r["total_cost"])
                sa_costs.append(sa_r["total_cost"])
            row = {
                "scenario": config["name"],
                "scale": scale,
                "M_loc": base.LOCAL_CAPACITY_PENALTY * scale,
                "M_edge": base.EDGE_CAPACITY_PENALTY * scale,
                "n_seeds": SEEDS_PER_SCALE,
                "qubo_feasible_pct": 100.0 * qubo_feasible / SEEDS_PER_SCALE,
                "sa_feasible_pct": 100.0 * sa_feasible / SEEDS_PER_SCALE,
                "qubo_mean_cost": mean(qubo_costs),
                "sa_mean_cost": mean(sa_costs),
            }
            rows.append(row)
            print(
                f"{config['name']:20s} scale={scale:>5.2f} "
                f"QUBO feas={row['qubo_feasible_pct']:6.2f}% (cost {row['qubo_mean_cost']:10.2f})  "
                f"SA feas={row['sa_feasible_pct']:6.2f}% (cost {row['sa_mean_cost']:10.2f})"
            )

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
