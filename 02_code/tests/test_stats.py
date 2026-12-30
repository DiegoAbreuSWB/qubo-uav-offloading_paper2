"""The statistics module reproduces the published functions and archived tests."""

import csv
import random

import numpy as np
import pytest

from uavsched import legacy_bridge as lb
from uavsched import stats
from uavsched.runner import ROOT

DATA = ROOT / "01_audit" / "historical_results"
QUBO = "QUBO feasible annealing"


@pytest.fixture(scope="module")
def published():
    return lb.legacy("additional_experiments")


def samples():
    rng = random.Random(5)
    yield [rng.gauss(-1, 3) for _ in range(50)]
    yield [float(rng.randrange(-3, 4)) for _ in range(50)]          # ties and zeros
    yield [0.0] * 30
    yield [1.0] * 10
    yield [rng.random() for _ in range(7)]


def test_functions_match_published(published):
    for d in samples():
        a = np.array(d)
        assert stats.bootstrap_ci(d) == pytest.approx(published.bootstrap_mean_ci(d), abs=1e-12)
        assert stats.wilcoxon_p(a) == pytest.approx(published.wilcoxon_pvalue(d), abs=1e-12)
        assert stats.rank_biserial(a) == pytest.approx(published.rank_biserial_effect(d), abs=1e-12)
    p = [0.01, 0.04, 0.03, 0.005, 1.0, 0.2]
    assert list(stats.holm(p)) == pytest.approx(published.holm_bonferroni(p), abs=1e-15)


def test_archived_main_comparisons():
    """Recomputes data/statistical_tests.csv (every column used in the paper) from the archived rows."""
    import pandas as pd

    detail = pd.read_csv(DATA / "outputs" / "article_extended_qubo" / "extended_method_details.csv")
    with open(DATA / "data" / "statistical_tests.csv", newline="") as fh:
        archived = list(csv.DictReader(fh))
    raw = []
    for r in archived:
        cell = detail[detail.config == r["scenario"]]
        method = cell[cell.method == QUBO].set_index("seed").total_cost
        reference = cell[cell.method == r["baseline_method"]].set_index("seed").total_cost.reindex(method.index)
        out = stats.paired(method.to_numpy(), reference.to_numpy())
        raw.append(out["p_raw"])
        for key, column in (("n", "n"), ("mean_diff", "mean_diff_qubo_minus_baseline"), ("ci_low", "ci95_low"), ("ci_high", "ci95_high"),
                            ("p_raw", "wilcoxon_p_raw"), ("rank_biserial", "effect_size")):
            assert out[key] == pytest.approx(float(r[column]), abs=1e-6), (r["scenario"], r["baseline_method"], key)
    assert archived
    assert list(stats.holm(raw)) == pytest.approx([float(r["wilcoxon_p_corrected"]) for r in archived], abs=1e-6)
