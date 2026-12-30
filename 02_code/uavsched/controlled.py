"""The cost rule of the controlled scenarios, in one place.

The published programs (02_code/legacy) generate the instances and remain the only source of the historical
results.  This module states their rule from 03_configs/controlled_scenarios.json, so that the paper can print it and
tests/test_controlled.py can compare it with the programs option by option.

``without_preference`` builds the same instances with another edge cost: no preferred slot and no preferred
server, and waiting charged as for onboard execution.  Tasks, releases, deadlines, priorities, durations, demands,
capacities, and all other costs are unchanged.
"""

from __future__ import annotations

from . import legacy_bridge as lb
from .instance import Instance
from .runner import load_config

SPEC = load_config("controlled_scenarios")


def rule_of(config: dict) -> dict:
    return SPEC["costs"][SPEC["cost_rule_of"][config.get("battery", "main")]]


def option_cost(rule: dict, task, setting: str, destination: str, slot: int, duration: int, demand: float = 1.0, preference: bool = True) -> float:
    """Assignment cost of one option.  ``task`` has the fields of the published programs."""
    waited = slot - task.release_slot
    if destination == "local":
        base = rule["local_high" if setting == "high" and "local_high" in rule else "local"][task.kind] + rule["wait"]["local"] * waited
    elif destination == "cloud":
        base = rule["cloud"][task.kind] + rule["wait"]["cloud"] * waited
    else:
        base = rule["edge"][task.kind]
        if preference:
            for (fixed, slope), gap in ((rule["server"], abs(int(destination.split("_")[1]) - task.preferred_edge)), (rule["slot"], abs(slot - task.preferred_edge_slot))):
                base += fixed + slope * gap if gap else 0.0
        else:
            base += rule["wait"]["local"] * waited
    late = max(0, slot + duration - task.deadline_slot)
    return base * demand + rule["late"]["critical" if task.kind == "critical" else "ordinary"] * task.priority * late


def without_preference(config: dict, seed: int) -> Instance:
    """The published instance without the preferred slot and server."""
    tasks, feasible, costs = lb.parts(config, seed)
    rule = rule_of(config)
    changed = dict(costs)
    for task in tasks:
        for destination, slot in feasible[task.id]:
            if destination.startswith("edge_"):
                old = costs[(task.id, destination, slot)]
                cost = option_cost(rule, task, config["pressure"], destination, slot, int(old.get("duration", 1)), float(old.get("compute_demand", 1.0)), preference=False)
                changed[(task.id, destination, slot)] = {**old, "objective": cost}
    return lb.to_instance(config["name"] + "/no_preference", tasks, feasible, changed, config)
