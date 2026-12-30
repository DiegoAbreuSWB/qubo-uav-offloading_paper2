"""table_param_noise() must detect a fully-skipped (config, profile) pair
correctly. The source data (run_noisy_fake_backend_experiments.summarize)
sets runs=0 and skipped_runs=len(skipped) for that case -- e.g. runs=0,
skipped_runs=30 -- which must be recognized as a skip rather than falling
through to float("") on the empty task_error_probability_mean field (as
happens for Medium-H and ME-M, which do not fit the 127-qubit Sherbrooke
profile). This test pins that behaviour so a future refactor of the
skip-detection condition cannot silently regress it.
"""

from __future__ import annotations

import generate_manuscript_tables as gmt


def test_table_param_noise_handles_fully_skipped_rows_without_crashing():
    gmt.table_param_noise()
    body = (gmt.TABLES_DIR / "tab_param_noise.tex").read_text(encoding="utf-8")
    assert "--" in body


def test_table_param_noise_skip_rows_use_runs_not_skipped_runs_equality():
    rows = gmt.read_csv(gmt.OUTPUTS / "fake_backend_noise" / "noisy_backend_summary.csv")
    fully_skipped = [r for r in rows if int(r["runs"]) == 0]
    assert fully_skipped, "fixture data should contain at least one fully-skipped (config, profile) row"
    for r in fully_skipped:
        assert int(r["skipped_runs"]) > 0
        assert r["task_error_probability_mean"] == ""
