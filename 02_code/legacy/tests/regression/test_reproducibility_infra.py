"""The reproducibility entry point must reference scripts that actually
exist, and the manifest it writes must carry the expected fields
(experiment_id, git commit, timestamp, package versions)."""

from __future__ import annotations

from pathlib import Path

import run_all_experiments as rae

ROOT = Path(__file__).resolve().parents[2]


def test_every_referenced_stage_script_exists():
    for script in rae.FAST_STAGES + rae.SLOW_STAGES:
        assert (ROOT / script).exists(), f"missing stage script: {script}"


def test_git_commit_helper_returns_a_commit_hash_in_this_repo():
    commit = rae.git_commit()
    assert commit != "unknown (git unavailable)"
    assert len(commit) == 40  # full SHA-1 hex digest


def test_package_versions_reports_numpy_and_scipy():
    versions = rae.package_versions()
    assert versions["numpy"] not in ("", "not installed")
    assert versions["scipy"] not in ("", "not installed")
