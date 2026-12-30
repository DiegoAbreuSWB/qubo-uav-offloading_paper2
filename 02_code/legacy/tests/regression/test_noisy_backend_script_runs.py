"""A minimal smoke test for run_noisy_fake_backend_experiments.py, so a
future change to qubo_size()'s signature (tasks, feasible, costs, config)
is caught immediately instead of silently breaking an unrelated script.
"""

from __future__ import annotations

import run_noisy_fake_backend_experiments as noisy


def test_run_instance_does_not_crash_on_the_smallest_config():
    config = noisy.CONFIGS[0]
    profile = noisy.PROFILES[0]
    row = noisy.run_instance(config, seed=90_000, profile=profile)
    assert isinstance(row, dict)
    assert "config" in row
