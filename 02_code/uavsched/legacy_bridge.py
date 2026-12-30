"""Read instances of the published generators into the common format.

The published scripts live unchanged in ``02_code/legacy`` and remain the only
source of the historical scenarios; nothing is re-implemented here.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

from .instance import CLOUD, EDGE, LOCAL, RES_EDGE, RES_LOCAL, Instance, InstanceBuilder

LEGACY = Path(__file__).resolve().parents[1] / "legacy"
_modules: dict[str, Any] = {}


def legacy(name: str):
    if name not in _modules:
        if str(LEGACY) not in sys.path:
            sys.path.insert(0, str(LEGACY))
        _modules[name] = importlib.import_module(name)
    return _modules[name]


def to_instance(name: str, tasks, feasible, costs, config) -> Instance:
    slots, edges = int(config["slots"]), int(config["edge_count"])
    b = InstanceBuilder(name, slots)
    for e in range(edges):
        for k in range(slots):
            b.add_cell(RES_EDGE, e, k, int(config["edge_capacity"]))
    for d in sorted({t.drone_id for t in tasks}):
        for k in range(slots):
            b.add_cell(RES_LOCAL, d, k, int(config.get("local_capacity", 1)))
    for position, task in enumerate(tasks):
        if task.id != position:
            raise ValueError("legacy task ids must equal their list position")
        for destination, slot in feasible[task.id]:
            entry = costs[(task.id, destination, slot)]
            duration = int(entry.get("duration", 1))
            demand = float(entry.get("compute_demand", 1.0))
            span = range(slot, slot + duration)
            if destination == "local":
                kind, dest, loads = LOCAL, 0, [(b.cell(RES_LOCAL, task.drone_id, t), demand) for t in span]
            elif destination.startswith("edge_"):
                e = int(destination.split("_")[1])
                kind, dest, loads = EDGE, 1 + e, [(b.cell(RES_EDGE, e, t), demand) for t in span]
            else:
                kind, dest, loads = CLOUD, 1 + edges, []
            b.add_option(kind, dest, slot, int(entry["completion_slot"]), entry["objective"], loads)
        b.close_task(task.release_slot, task.deadline_slot, task.priority, task.kind == "critical")
    return b.build(source="legacy", edges=edges)


# (battery, module, attribute with the configurations, first seed of the published runs)
BATTERIES = {
    "main": ("run_article_extended_experiments", "CONFIGS", 50_000),
    "heterogeneous": ("heterogeneous_duration_experiments", "HETEROGENEOUS_CONFIGS", 2_000_000),
    "non_adversarial": ("non_adversarial_experiments", "NON_ADVERSARIAL_CONFIGS", 3_000_000),
    "overload": ("additional_experiments", "OVERLOAD_CONFIGS", 900_000),
    "cloud_relief": ("additional_experiments", "CLOUD_RELIEF_CONFIGS", 1_100_000),
}
LABELS = {
    "tiny_exact": "Tiny", "small_medium": "Small-M", "small_high": "Small-H", "medium_high": "Medium-H",
    "larger_high": "Large-H", "multi_edge_medium": "ME-M", "multi_edge_high": "ME-H",
    "het_small": "HET-S", "het_medium": "HET-M", "het_high": "HET-H",
    "nonadv_small": "RANDOM-S", "nonadv_medium": "RANDOM-M", "uniform_small": "UNIFORM-S",
    "uniform_medium": "UNIFORM-M", "mixed_small": "MIXED-S", "mixed_medium": "MIXED-M",
    "overload_small": "Overload-S", "overload_medium": "Overload-M", "overload_multiedge": "Overload-ME",
    "cloud_relief_small": "Cloud-S", "cloud_relief_medium": "Cloud-M", "cloud_relief_multiedge": "Cloud-ME",
}


def configs(battery: str) -> list[dict[str, Any]]:
    module, attribute, start = BATTERIES[battery]
    return [dict(c, battery=battery, seed_start=start + 10_000 * i) for i, c in enumerate(getattr(legacy(module), attribute))]


def find_config(name: str) -> dict[str, Any]:
    for battery in BATTERIES:
        for config in configs(battery):
            if config["name"] == name:
                return config
    raise KeyError(name)


def parts(config: dict[str, Any], seed: int):
    """Tasks, options and costs exactly as the published programs generate them."""
    battery = config.get("battery", "main")
    if battery == "heterogeneous":
        return legacy("heterogeneous_duration_experiments").build_heterogeneous_instance(config, seed)
    if battery == "non_adversarial":
        return legacy("non_adversarial_experiments").build_instance(config, seed)
    return legacy("additional_experiments").build_instance(config, seed)


def make(config: dict[str, Any], seed: int) -> Instance:
    """Instance of a published scenario for a given generator seed."""
    return to_instance(config["name"], *parts(config, seed), config)


def scale_config(n_tasks: int, seeds: int) -> dict[str, Any]:
    return legacy("scalability_experiments").make_scale_config(n_tasks, seeds)
