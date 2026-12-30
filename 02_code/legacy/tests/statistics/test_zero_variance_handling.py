"""The "all paired differences are zero" edge case (two
methods tying on every seed) must be handled explicitly everywhere,
without silently invalid statistics or unguarded warnings.
"""

from __future__ import annotations

import warnings

import additional_experiments as ae


def test_wilcoxon_and_paired_t_handle_all_zero_differences():
    diffs = [0.0] * 50
    assert ae.wilcoxon_pvalue(diffs) == 1.0
    assert ae.paired_t_pvalue(diffs) == 1.0
    assert ae.rank_biserial_effect(diffs) == 0.0


def test_wilcoxon_and_paired_t_handle_all_identical_nonzero_differences():
    diffs = [3.5] * 20
    assert ae.paired_t_pvalue(diffs) == 0.0  # mean != 0, zero variance -> reject with p=0
    assert ae.wilcoxon_pvalue(diffs) != 1.0  # a genuine, consistent non-zero difference


def test_shapiro_pvalue_returns_none_without_warning_for_zero_variance_input():
    """Before this fix, scipy.stats.shapiro on constant input emitted an
    unguarded RuntimeWarning ("invalid value encountered in scalar
    divide") and returned nan; shapiro_pvalue must now detect this case
    itself and return None, raising no warning at all."""
    diffs = [0.0] * 50
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning now raises, failing the test
        result = ae.shapiro_pvalue(diffs)
    assert result is None


def test_shapiro_pvalue_still_computes_for_genuinely_variable_input():
    diffs = [0.1, -0.4, 0.9, -1.2, 0.3, 0.05, -0.6, 1.1, -0.2, 0.7]
    result = ae.shapiro_pvalue(diffs)
    assert result is not None
    assert 0.0 <= result <= 1.0
