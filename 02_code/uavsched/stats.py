"""Paired statistics of the revision.

The protocol is the published one: mean +- SD, paired difference with a 95%
percentile bootstrap interval (5000 resamples, seed 20260630), paired Wilcoxon
signed-rank test on the non-zero differences, signed rank-biserial effect, and
Holm correction inside declared families.  Before ranking, differences are rounded to
1e-9: otherwise the noise of floating-point sums breaks ties.  ``tests/test_stats.py`` checks these
functions against the published implementation and its archived output.

A difference is always ``method - reference`` on costs: negative values favour the
method.  When all differences are zero the test is not defined; p = 1 and an
effect of 0 are reported together with the number of non-zero pairs, and nothing
is claimed about equivalence.

Some comparisons cannot be lost: an annealer that starts from the best greedy
schedule and returns the best state it visits is never worse than that schedule, and
a certified optimum is never worse than any feasible schedule.  For these pairs a
test only says that some instances improved, so they are described by the mean
difference and the share of improved instances, without a p-value.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from .kernel import njit
from .pyrand import randbelow, seed_state

DECIMALS = 9  # costs are sums of floats: differences that are equal in exact arithmetic may differ by about 1e-14
RESAMPLES, SEED = 5000, 20260630
MIN_PAIRS = 5  # below this no interval is reported


@njit(cache=True)
def _resampled_means(values, resamples, seed):
    rng = seed_state(seed)
    n = len(values)
    out = np.empty(resamples)
    for r in range(resamples):
        total = 0.0
        for _ in range(n):
            total += values[randbelow(rng, n)]
        out[r] = total / n
    return np.sort(out)


def bootstrap_ci(values: Iterable[float], resamples: int = RESAMPLES, seed: int = SEED) -> tuple[float, float]:
    v = np.asarray(list(values), dtype=np.float64)
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float(v[0])
    means = _resampled_means(v, resamples, seed)
    return float(means[int(0.025 * resamples)]), float(means[int(0.975 * resamples)])


def nonzero_part(diffs: np.ndarray) -> np.ndarray:
    """Differences other than zero, rounded so that equal ones are ties and share their rank."""
    d = np.round(np.asarray(diffs, dtype=float), DECIMALS)
    return d[d != 0]


def wilcoxon_p(diffs: np.ndarray) -> float:
    nonzero = nonzero_part(diffs)
    if len(nonzero) == 0:
        return 1.0
    return float(stats.wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided").pvalue)


def rank_biserial(diffs: np.ndarray) -> float:
    nonzero = nonzero_part(diffs)
    if len(nonzero) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero))
    return float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())


def holm(p: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p), dtype=float)
    order = np.argsort(p, kind="stable")
    out, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def paired(method: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """All paired quantities for one comparison (arrays aligned by instance)."""
    method, reference = np.asarray(method, dtype=float), np.asarray(reference, dtype=float)
    if len(method) != len(reference) or not (np.isfinite(method).all() and np.isfinite(reference).all()):
        raise ValueError("paired values must be aligned and finite")
    d = method - reference
    low, high = bootstrap_ci(d)
    moved = nonzero_part(d)
    return {"n": len(d), "mean_method": float(method.mean()), "sd_method": float(method.std(ddof=1)) if len(d) > 1 else 0.0,
            "mean_reference": float(reference.mean()), "sd_reference": float(reference.std(ddof=1)) if len(d) > 1 else 0.0,
            "mean_diff": float(d.mean()), "ci_low": low, "ci_high": high, "median_diff": float(np.median(d)),
            "gain_pct": float(100 * (reference.mean() - method.mean()) / reference.mean()) if reference.mean() else float("nan"),
            "nonzero": len(moved), "wins": int(np.sum(moved < 0)), "losses": int(np.sum(moved > 0)),
            "p_raw": wilcoxon_p(d), "rank_biserial": rank_biserial(d)}


def compare(rows: pd.DataFrame, comparisons: list[tuple[str, str]], by: list[str], value: str = "cost", unit: str = "seed",
            family: list[str] | None = None, require_feasible: bool = True, constructed=lambda key, method, reference: False) -> pd.DataFrame:
    """Paired comparisons per cell of ``by``; Holm inside each value of ``family`` (default: all rows together).

    Pairs in which either schedule is infeasible are not compared on cost: they are
    counted in ``infeasible_method`` / ``infeasible_reference`` and leave the pair out.
    ``planned`` counts the units of the cell, so a unit missing for one method shows.
    ``constructed`` marks the comparisons that the method cannot lose: no p-value.
    ``mean_agrees`` is false when the mean difference and the rank test point in opposite directions.
    """
    out = []
    for key, cell in rows.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        table = {m: g.set_index(unit) for m, g in cell.groupby("method")}
        planned = cell[unit].nunique()
        for method, reference in comparisons:
            if method not in table or reference not in table:
                continue
            a, b = table[method], table[reference]
            if a.index.has_duplicates or b.index.has_duplicates or not a.index.equals(b.index):
                common = a.index.intersection(b.index)
                if a.index.has_duplicates or b.index.has_duplicates:
                    raise ValueError(f"duplicated units in {key} {method} {reference}")
                a, b = a.loc[common], b.loc[common]
            ok = (a.feasible.astype(bool) & b.feasible.astype(bool)) if require_feasible else pd.Series(True, index=a.index)
            entry = dict(zip(by, key), method=method, reference=reference, planned=planned, missing=planned - len(a),
                         infeasible_method=int((~a.feasible.astype(bool)).sum()), infeasible_reference=int((~b.feasible.astype(bool)).sum()))
            if ok.sum() >= 1:
                entry.update(paired(a.loc[ok, value].to_numpy(), b.loc[ok, value].to_numpy()))
                entry["improved_pct"] = 100 * entry["wins"] / entry["n"]
                if ok.sum() < MIN_PAIRS:
                    entry.update(ci_low=np.nan, ci_high=np.nan)
                entry["by_construction"] = bool(constructed(dict(zip(by, key)), method, reference))
                if entry["by_construction"]:
                    worst = float((a.loc[ok, value].to_numpy() - b.loc[ok, value].to_numpy()).max())
                    if worst > 1e-6 * max(1.0, abs(entry["mean_reference"])):
                        raise AssertionError(f"{method} lost to {reference} in {key}, which should be impossible")
                    entry.update(p_raw=np.nan, rank_biserial=np.nan)
                else:
                    entry["mean_agrees"] = bool(entry["mean_diff"] * entry["rank_biserial"] >= 0)
            out.append(entry)
    result = pd.DataFrame(out)
    result["p_holm"] = np.nan
    groups = [result.index] if not family else result.groupby(family, sort=False).groups.values()
    for index in groups:
        valid = [i for i in index if np.isfinite(result.loc[i, "p_raw"])]
        result.loc[valid, "p_holm"] = holm(result.loc[valid, "p_raw"])
    return result
