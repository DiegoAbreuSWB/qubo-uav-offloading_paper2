"""scalability_experiments.qubo_scale_metrics uses an O(n) tally instead
of qubo_builder.build_qubo's O(n^2) pairwise expansion (the explicit
builder is only tractable up to a few hundred variables in pure Python).
The two must agree exactly on every scenario where both are computable; this guards
against the tally silently drifting out of sync with the validated
explicit-QUBO construction it is meant to approximate cheaply.
"""

from __future__ import annotations

import qubo_builder as qb
import run_article_extended_experiments as base
import scalability_experiments as se


def test_fast_scale_metrics_match_explicit_qubo_builder_on_main_battery():
    for config in base.CONFIGS:
        tasks = base.generate_instance(config, 50000)
        feasible, costs = base.build_costs(tasks, config)
        model = qb.build_qubo(tasks, feasible, costs, config)
        fast = se.qubo_scale_metrics(config, seed=50000)
        assert fast["n_assignment"] == model.n_assignment, config["name"]
        assert fast["n_slack_total"] == model.n_slack_total, config["name"]
        assert fast["n_qubo_total"] == model.n_total, config["name"]
        assert fast["quadratic_terms_nonzero"] == model.n_quadratic_nonzero, config["name"]


def test_fast_scale_metrics_match_on_a_small_scale_point_too():
    config = se.make_scale_config(10, seeds=1)
    tasks = base.generate_instance(config, 777)
    feasible, costs = base.build_costs(tasks, config)
    model = qb.build_qubo(tasks, feasible, costs, config)
    fast = se.qubo_scale_metrics(config, seed=777)
    assert fast["quadratic_terms_nonzero"] == model.n_quadratic_nonzero
    assert fast["n_qubo_total"] == model.n_total
