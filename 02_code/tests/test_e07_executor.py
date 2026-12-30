"""The slot-by-slot executor must reproduce a plan exactly when the link is the one the plan was made for."""

import math

import numpy as np
import pytest

from analysis.e07_executor import simulate
from batteries import e07_flypaw as e07
from uavsched import physical as ph
from uavsched import solvers as sv
from uavsched.instance import LOCAL, evaluate

CONDITIONS = [c for c in e07.CFG["conditions"] if c["tasks"]["tasks"] == 50]


@pytest.mark.parametrize("condition", CONDITIONS, ids=lambda c: c["name"])
@pytest.mark.parametrize("rule", ["EDF", "Priority"])
def test_same_link_same_schedule(condition, rule):
    for seed in (700_100, 700_101):
        system, tasks, rate = e07.parts(condition, seed)
        inst = ph.build("t", system, tasks, rate)
        plan = np.asarray(sv.run_greedy(inst, rule))
        reference = evaluate(inst, plan)
        if not reference["feasible"]:
            continue
        got = simulate(inst, plan, system, tasks, rate[0, 0], math.inf)
        assert got["abandoned"] == 0
        assert got["cost"] == pytest.approx(reference["cost"], rel=1e-9)
        assert got["deadline_critical"] == pytest.approx(reference["deadline_critical"])


def test_dead_link_moves_everything_onboard():
    condition = CONDITIONS[0]
    system, tasks, rate = e07.parts(condition, 700_100, "constant")
    inst = ph.build("t", system, tasks, rate)
    plan = np.asarray(sv.run_greedy(inst, "Arrival"))
    offloaded = int((inst.kind[plan] != LOCAL).sum())
    got = simulate(inst, plan, system, tasks, np.zeros(rate.shape[2]), 5.0)
    assert offloaded > 0 and got["abandoned"] == offloaded
