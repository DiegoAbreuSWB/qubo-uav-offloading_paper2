"""Common instance format for every battery of the revision.

An instance is a set of tasks, each with a list of candidate *options*
(destination, start slot).  An option carries

* its linear cost ``obj`` (assignment cost, including the lateness penalty),
* its raw cost components (physical units, for reporting), and
* the integer units it occupies in each resource cell.

A resource cell is one (resource, slot) pair with an integer capacity.  Three
resource families exist: edge compute, local compute and uplink.  Because the
occupancy is stored per option and per cell, a task whose upload or processing
spans several slots -- or whose duration depends on its start slot -- is
represented without any special case.  Greedy rules, local search, annealing,
branch-and-bound, the MILP and the explicit QUBO all read this same object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

LOCAL, EDGE, CLOUD = 0, 1, 2
KIND_NAMES = ("local", "edge", "cloud")
RES_EDGE, RES_LOCAL, RES_UPLINK = 0, 1, 2
RES_NAMES = ("edge", "local", "uplink")
# Base weights of the published heuristic (edge 900, local 450). The uplink
# family did not exist in the published batteries; it uses the edge weight.
BASE_PENALTY = np.array([900.0, 450.0, 900.0])


@dataclass
class Instance:
    name: str
    opt_ptr: np.ndarray        # int64[n_tasks + 1]
    obj: np.ndarray            # float64[n_options]
    kind: np.ndarray           # int64[n_options]: LOCAL / EDGE / CLOUD
    dest: np.ndarray           # int64[n_options]: 0 local, 1..E edge, E+1 cloud
    slot: np.ndarray           # int64[n_options]: start slot
    completion: np.ndarray     # int64[n_options]
    load_ptr: np.ndarray       # int64[n_options + 1]
    load_cell: np.ndarray      # int64[nnz]
    load_amt: np.ndarray       # int64[nnz]
    cap: np.ndarray            # int64[n_cells]
    res: np.ndarray            # int64[n_cells]: RES_EDGE / RES_LOCAL / RES_UPLINK
    cell_label: list           # [(family, resource_id, slot)]
    release: np.ndarray
    deadline: np.ndarray
    priority: np.ndarray
    critical: np.ndarray       # bool
    slots: int
    components: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_tasks(self) -> int:
        return len(self.opt_ptr) - 1

    @property
    def n_options(self) -> int:
        return len(self.obj)

    def options_of(self, task: int) -> range:
        return range(int(self.opt_ptr[task]), int(self.opt_ptr[task + 1]))


class InstanceBuilder:
    """Accumulates tasks and options, then freezes them into arrays."""

    def __init__(self, name: str, slots: int):
        self.name, self.slots = name, slots
        self._cells: dict[tuple[int, int, int], int] = {}
        self._cap: list[int] = []
        self._res: list[int] = []
        self._label: list[tuple[str, int, int]] = []
        self._ptr, self._obj, self._kind, self._dest, self._slot, self._done = [0], [], [], [], [], []
        self._lptr, self._lcell, self._lamt = [0], [], []
        self._comp: dict[str, list[float]] = {}
        self._tasks: list[tuple[int, int, float, bool]] = []

    def add_cell(self, family: int, resource_id: int, slot: int, capacity: int) -> int:
        key = (family, resource_id, slot)
        if int(capacity) != capacity:
            raise ValueError(f"capacity must be an integer number of units, got {capacity}")
        self._cells[key] = len(self._cap)
        self._cap.append(int(capacity))
        self._res.append(family)
        self._label.append((RES_NAMES[family], resource_id, slot))
        return self._cells[key]

    def cell(self, family: int, resource_id: int, slot: int) -> int:
        return self._cells[(family, resource_id, slot)]

    def add_option(self, kind: int, dest: int, slot: int, completion: int, obj: float,
                   loads: list[tuple[int, int]], components: dict[str, float] | None = None) -> None:
        self._obj.append(float(obj))
        self._kind.append(kind)
        self._dest.append(dest)
        self._slot.append(slot)
        self._done.append(completion)
        for cell, amount in loads:
            if int(amount) != amount or amount <= 0:
                raise ValueError(f"loads must be positive integers, got {amount}")
            self._lcell.append(cell)
            self._lamt.append(int(amount))
        self._lptr.append(len(self._lcell))
        for key, value in (components or {}).items():
            self._comp.setdefault(key, []).append(float(value))

    def close_task(self, release: int, deadline: int, priority: float, critical: bool) -> None:
        if len(self._obj) == self._ptr[-1]:
            raise ValueError(f"task {len(self._tasks)} of {self.name} has no feasible option inside the horizon")
        self._ptr.append(len(self._obj))
        self._tasks.append((release, deadline, priority, critical))

    def build(self, **meta: Any) -> Instance:
        i64 = lambda v: np.asarray(v, dtype=np.int64)
        for key, values in self._comp.items():
            if len(values) != len(self._obj):
                raise ValueError(f"component {key} missing in some options")
        return Instance(
            name=self.name, opt_ptr=i64(self._ptr), obj=np.asarray(self._obj, dtype=np.float64), kind=i64(self._kind),
            dest=i64(self._dest), slot=i64(self._slot), completion=i64(self._done), load_ptr=i64(self._lptr),
            load_cell=i64(self._lcell), load_amt=i64(self._lamt), cap=i64(self._cap), res=i64(self._res),
            cell_label=self._label, release=i64([t[0] for t in self._tasks]), deadline=i64([t[1] for t in self._tasks]),
            priority=np.asarray([t[2] for t in self._tasks], dtype=np.float64),
            critical=np.asarray([t[3] for t in self._tasks], dtype=bool), slots=self.slots,
            components={k: np.asarray(v, dtype=np.float64) for k, v in self._comp.items()}, meta=dict(meta),
        )


def cell_loads(inst: Instance, assignment: np.ndarray) -> np.ndarray:
    load = np.zeros(len(inst.cap), dtype=np.int64)
    for option in assignment:
        a, b = inst.load_ptr[option], inst.load_ptr[option + 1]
        np.add.at(load, inst.load_cell[a:b], inst.load_amt[a:b])
    return load


def evaluate(inst: Instance, assignment: np.ndarray, penalty: np.ndarray | None = None) -> dict[str, Any]:
    """Independent (NumPy) evaluation of one assignment, not used by the kernels.

    ``cost`` is the original linear objective; ``energy`` adds the capacity
    penalties and is what the annealers minimise.  They coincide when feasible.
    """
    assignment = np.asarray(assignment, dtype=np.int64)
    n = inst.n_tasks
    if len(assignment) != n or np.any(assignment < inst.opt_ptr[:-1]) or np.any(assignment >= inst.opt_ptr[1:]):
        raise ValueError("assignment must select exactly one own option per task")
    load = cell_loads(inst, assignment)
    over = np.maximum(0, load - inst.cap)
    cost = 0.0
    for option in assignment:
        cost += inst.obj[option]
    out: dict[str, Any] = {"cost": cost}
    energy = cost
    weights = BASE_PENALTY if penalty is None else penalty
    for family, name in enumerate(RES_NAMES):
        mask = inst.res == family
        square = int(np.sum(over[mask] ** 2))
        energy += weights[family] * square
        out[f"overflow_{name}"] = int(over[mask].sum())
        out[f"violated_cells_{name}"] = int(np.count_nonzero(over[mask]))
        total = int(inst.cap[mask].sum())
        out[f"util_{name}"] = float(load[mask].sum() / total) if total else float("nan")
        out[f"peak_util_{name}"] = float(np.max(load[mask] / np.maximum(inst.cap[mask], 1))) if mask.any() else float("nan")
    out["energy"] = energy
    out["overflow_total"] = int(over.sum())
    out["overflow_sq"] = int(np.sum(over ** 2))
    out["feasible"] = bool(over.sum() == 0)
    late = np.maximum(0, inst.completion[assignment] - inst.deadline)
    crit = inst.critical
    out["deadline_all"] = float(np.mean(late == 0))
    out["deadline_critical"] = float(np.mean(late[crit] == 0)) if crit.any() else float("nan")
    out["deadline_noncritical"] = float(np.mean(late[~crit] == 0)) if (~crit).any() else float("nan")
    out["weighted_tardiness"] = float(np.sum(inst.priority * late))
    for k, name in enumerate(KIND_NAMES):
        chosen = inst.kind[assignment] == k
        out[f"n_{name}"] = int(chosen.sum())
        out[f"critical_{name}"] = float(np.mean(chosen[crit])) if crit.any() else float("nan")
    for key, values in inst.components.items():
        out[f"c_{key}"] = float(np.sum(values[assignment]))
    return out
