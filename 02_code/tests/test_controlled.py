"""The generators of the controlled scenarios against their description in 03_configs/controlled_scenarios.json."""

import math

import pytest

from batteries import e03_scalability as e03
from uavsched import controlled as ct
from uavsched import legacy_bridge as lb
from uavsched.instance import EDGE, RES_EDGE, RES_LOCAL

SPEC = ct.SPEC
CONFIGS = [c for battery in lb.BATTERIES for c in lb.configs(battery)]
SWEEPS = [{**c, "battery": {"heterogeneous": "heterogeneous"}.get(c["workload"], "non_adversarial" if c["order"] == "uncorrelated" else "main"), "variant": "random", "heterogeneous": True, "pressure": "medium"}
          for c in e03.CFG["configs"] if c["policy"] != "published" and c["tasks"] <= 250]


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: c["name"])
def test_scenario_table_matches_the_programs(config):
    entry = SPEC["scenarios"][lb.LABELS[config["name"]]]
    assert (entry["tasks"], entry["critical"], entry["slots"], entry["servers"], entry["edge_capacity"], entry["setting"], entry["seeds"], entry["first_seed"]) == (
        config["tasks"], config["critical"], config["slots"], config["edge_count"], config["edge_capacity"], config["pressure"], config["seeds"], config["seed_start"])
    assert (entry["proposals_per_restart"], entry["restarts"], entry["penalty_scale"]) == (config["iterations"], config["restarts"], config.get("capacity_penalty_scale", 1.0))
    inst = lb.make(config, config["seed_start"])
    for resource, capacity in ((RES_EDGE, entry["edge_capacity"]), (RES_LOCAL, entry["local_capacity"])):
        assert set(inst.cap[inst.res == resource]) == {capacity}


@pytest.mark.parametrize("config", CONFIGS + SWEEPS, ids=lambda c: c["name"])
def test_every_option_has_the_documented_cost(config):
    rule = ct.rule_of(config)
    for k in range(3 if config["tasks"] > 100 else 20):
        tasks, feasible, costs = lb.parts(config, config.get("seed_start", 77_000_000) + k)
        for task in tasks:
            for destination, slot in feasible[task.id]:
                entry = costs[(task.id, destination, slot)]
                duration, demand = int(entry.get("duration", 1)), float(entry.get("compute_demand", 1.0))
                if isinstance(rule["duration"], dict):
                    assert duration == rule["duration"][lb.legacy("run_article_extended_experiments").destination_kind(destination)] and demand == 1
                else:
                    assert duration in SPEC["tasks"]["heterogeneous"]["p"][destination.split("_")[0]] and demand in SPEC["tasks"]["heterogeneous"]["c"]
                assert ct.option_cost(rule, task, config["pressure"], destination, slot, duration, demand) == pytest.approx(entry["objective"], abs=1e-9)


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: c["name"])
def test_releases_and_deadlines_follow_the_documented_rules(config):
    battery, n, slots = config["battery"], config["tasks"], config["slots"]
    low, high = SPEC["tasks"]["cloud_relief" if battery == "cloud_relief" else "common"]["critical_priority"]
    s = max(1, slots // 2) if battery == "cloud_relief" else max(1, slots // 3)
    uavs = SPEC["tasks"]["cloud_relief"]["uavs"][lb.LABELS[config["name"]]] if battery == "cloud_relief" else max(3, math.ceil(n / 2))
    for k in range(20):
        tasks = lb.parts(config, config["seed_start"] + k)[0]
        assert len(tasks) == n and (sum(t.kind == "critical" for t in tasks) == config["critical"] or config.get("variant") == "mixed")
        for t in tasks:
            i, pref, r, tau = int(t.label.rsplit("_", 1)[1]), t.preferred_edge_slot, t.release_slot, t.deadline_slot
            critical = t.kind == "critical"
            assert t.priority == {"low": 1.0, "normal": 2.0}.get(t.kind) if not critical else low <= t.priority <= high
            assert 0 <= t.drone_id < uavs and t.preferred_edge == i % config["edge_count"]
            if battery == "non_adversarial":
                assert 0 <= r < tau <= slots and r <= pref <= slots - 1 or config["variant"] == "mixed"
                if config["variant"] == "uniform":
                    assert tau == slots and r == (t.id * (slots - 1)) // (n - 1)
                continue
            if critical:
                assert pref == min(slots - 1, s + i % (slots - s)) and r == pref - 1
                assert tau == {"overload": min(slots, r + 1), "cloud_relief": min(slots + 1, pref + 2)}.get(battery, min(slots, pref + 1))
            elif battery == "cloud_relief":
                assert pref == min(slots - 1, s + (0, -1, 1)[i % 3]) and r == (0 if i % 2 == 0 else pref - 1) and tau == min(slots + 1, pref + 3)
            else:
                assert pref == i % (slots - 1) and r == 0
                expected = slots if config["pressure"] != "high" else min(slots, max(pref + 2, slots - 1))
                assert tau == (min(slots, r + 2) if battery == "overload" else expected)


@pytest.mark.parametrize("name", ["small_high", "het_medium", "overload_small", "cloud_relief_multiedge"])
def test_the_control_changes_only_the_edge_costs(name):
    config = lb.find_config(name)
    a, b = lb.make(config, config["seed_start"]), ct.without_preference(config, config["seed_start"])
    for field in ("opt_ptr", "kind", "dest", "slot", "completion", "load_ptr", "load_cell", "load_amt", "cap", "release", "deadline", "priority"):
        assert (getattr(a, field) == getattr(b, field)).all()
    assert (a.obj[a.kind != EDGE] == b.obj[a.kind != EDGE]).all()
    for i in range(b.n_tasks):  # equal servers, and never cheaper to wait
        options = [(int(b.slot[o]), round(float(b.obj[o]), 9)) for o in b.options_of(i) if b.kind[o] == EDGE]
        by_slot = {k: {c for s_, c in options if s_ == k} for k, _ in options}
        assert all(len(v) == 1 for v in by_slot.values())
        ordered = [by_slot[k].copy().pop() for k in sorted(by_slot)]
        assert ordered == sorted(ordered)


def test_first_sweep_follows_the_documented_growth():
    for n in (25, 50, 100, 250, 500, 1000):
        c, e = lb.scale_config(n, 0), math.ceil(n / 40)
        assert (c["slots"], c["edge_count"], c["edge_capacity"], c["critical"], c["iterations"]) == (
            min(24, max(6, math.ceil(n / 15))), e, max(2, math.ceil(n / (15 * e))), math.ceil(n / 6), min(3000, 800 + 3 * n))
