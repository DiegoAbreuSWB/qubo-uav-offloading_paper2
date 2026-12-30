"""Explicit slack-expanded QUBO construction.

This module builds, term-for-term, the QUBO described in the
manuscript's "QUBO Formulation" section:

    Q(u) = Q_cost(x) + Q_hot(x) + Q_loc(x,z) + Q_edge(x,z) [+ Q_bw(x,z)]

from the SAME constrained temporal assignment model defined
in ``run_article_extended_experiments.py`` (``Task``, ``feasible_options``,
``build_costs``). It does not reimplement the model; it reads
``feasible``/``costs`` produced by that module and turns them into an
explicit linear/quadratic/constant QUBO.

Conventions:

- ``u = [x; z]``: assignment variables first (one binary per
  ``(task_id, destination, slot)`` in the task's feasible set, in the
  order tasks/options are iterated), then slack variables grouped by kind
  (local, edge, bandwidth), each group ordered by (resource_id, slot, bit).
- Local/edge/bandwidth capacity at slot ``k`` counts every assignment
  variable whose OCCUPIED INTERVAL ``[slot, slot+duration-1]`` covers
  ``k``. When every duration is 1 this reduces exactly to the
  paper's literal per-slot equation.
- Per-task computational demand ``c_i`` and bandwidth size ``s_i`` are not
  represented anywhere in the live ``Task``/scenario-generator pipeline;
  this builder defaults ``c_i=1`` for
  every task (matching the paper's own disclaimer that reported results
  are "consistent with c_i=1") and treats bandwidth as absent unless a
  caller explicitly supplies ``bandwidth=BandwidthSpec(...)``.
- Local capacity ``C^{loc}_{dk}`` is fixed at 1 everywhere, matching every
  other capacity check in the codebase (``schedule_greedy``,
  ``exact_branch_and_bound``, ``evaluate_assignment``).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Iterable


AssignmentKey = tuple[int, str, int]  # (task_id, destination, slot)
SlackKey = tuple[str, int, int, int]  # (kind, resource_id, slot, bit)


def slack_bit_count(capacity: int) -> int:
    """Minimal number of bits so that sum_{r=0}^{nbits-1} 2^r >= capacity.

    This is the smallest binary slack register that can represent every
    integer slack value in [0, capacity], as required for the equality
    g = load + slack - capacity = 0 to be reachable for every feasible load.
    """
    if capacity <= 0:
        return 0
    nbits = 1
    while (2**nbits) - 1 < capacity:
        nbits += 1
    return nbits


@dataclass
class BandwidthSpec:
    """Optional bandwidth data, since Task has no s_i field today.

    size: task_id -> s_i (data size / bandwidth units consumed if sent to an edge).
    capacity: (edge_id, slot) -> C^bw_{ek}. Missing entries mean unconstrained.
    """

    size: dict[int, float]
    capacity: dict[tuple[int, int], float]


@dataclass
class QUBOModel:
    n_assignment: int
    n_slack_local: int
    n_slack_edge: int
    n_slack_bw: int
    var_index: dict[AssignmentKey, int]
    slack_index: dict[SlackKey, int]
    linear: dict[int, float]
    quadratic: dict[tuple[int, int], float]
    constant: float
    penalties: dict[str, float]
    index_var: dict[int, AssignmentKey | SlackKey] = field(default_factory=dict)

    @property
    def n_slack_total(self) -> int:
        return self.n_slack_local + self.n_slack_edge + self.n_slack_bw

    @property
    def n_total(self) -> int:
        return self.n_assignment + self.n_slack_total

    @property
    def n_linear_nonzero(self) -> int:
        return sum(1 for value in self.linear.values() if value != 0.0)

    @property
    def n_quadratic_nonzero(self) -> int:
        return sum(1 for value in self.quadratic.values() if value != 0.0)

    @property
    def density(self) -> float:
        """Fraction of the n*(n+1)/2 upper-triangular (incl. diagonal) QUBO
        matrix entries that are non-zero (diagonal = linear terms)."""
        n = self.n_total
        if n == 0:
            return 0.0
        upper_entries = n * (n + 1) // 2
        return (self.n_linear_nonzero + self.n_quadratic_nonzero) / upper_entries

    def energy(self, u: Iterable[int]) -> float:
        u = list(u)
        if len(u) != self.n_total:
            raise ValueError(f"expected {self.n_total} bits, got {len(u)}")
        total = self.constant
        for idx, value in enumerate(u):
            if value and idx in self.linear:
                total += self.linear[idx]
        for (a, b), coeff in self.quadratic.items():
            if u[a] and u[b]:
                total += coeff
        return total

    def decode(self, u: Iterable[int]) -> dict[int, tuple[str, int]] | None:
        """Decode assignment bits into {task_id: (destination, slot)}.

        Returns None if one-hot is violated (any task has != 1 selected
        option among its own assignment variables).
        """
        u = list(u)
        by_task: dict[int, list[AssignmentKey]] = {}
        for key, idx in self.var_index.items():
            if u[idx]:
                by_task.setdefault(key[0], []).append(key)
        tasks_seen = {key[0] for key in self.var_index}
        assignment: dict[int, tuple[str, int]] = {}
        for task_id in tasks_seen:
            chosen = by_task.get(task_id, [])
            if len(chosen) != 1:
                return None
            _, destination, slot = chosen[0]
            assignment[task_id] = (destination, slot)
        return assignment


def _add_square_penalty(
    linear: dict[int, float],
    quadratic: dict[tuple[int, int], float],
    weight: float,
    terms: list[tuple[int, float]],
    constant_term: float,
) -> float:
    """Adds weight * (constant_term + sum_v coeff_v * x_v)^2 to a QUBO given
    as (linear, quadratic, running constant). Returns the constant delta.

    Expansion for binary x (x^2 = x):
      (c + sum a_v x_v)^2 = c^2 + sum_v (2*c*a_v + a_v^2) x_v + 2 sum_{v<w} a_v*a_w x_v*x_w
    """
    constant_delta = weight * constant_term**2
    for v, a_v in terms:
        linear[v] = linear.get(v, 0.0) + weight * (2 * constant_term * a_v + a_v**2)
    for (v, a_v), (w, a_w) in itertools.combinations(terms, 2):
        key = (v, w) if v < w else (w, v)
        quadratic[key] = quadratic.get(key, 0.0) + weight * 2 * a_v * a_w
    return constant_delta


def default_penalties(
    tasks, feasible: dict[int, list[tuple[str, int]]], costs: dict[tuple[int, str, int], dict[str, Any]]
) -> dict[str, float]:
    """A defensible, automatically-derived penalty scale (formalized and
    sensitivity-tested further elsewhere; this default is only meant to be
    "large enough" for equivalence validation).

    Bound: violating one constraint must cost more than the largest possible
    cost swing available anywhere in the instance, i.e. more than
    (max objective - min objective) summed over the number of tasks that
    could simultaneously exploit the violation. We conservatively use
    10x the total cost range across all options as a single shared scale
    for A, M_loc, M_edge, M_bw.
    """
    objectives = [entry["objective"] for entry in costs.values()]
    spread = (max(objectives) - min(objectives)) if objectives else 1.0
    scale = max(10.0 * spread, 100.0)
    return {"A": scale, "M_loc": scale, "M_edge": scale, "M_bw": scale}


def build_qubo(
    tasks,
    feasible: dict[int, list[tuple[str, int]]],
    costs: dict[tuple[int, str, int], dict[str, Any]],
    config: dict[str, Any],
    *,
    penalties: dict[str, float] | None = None,
    bandwidth: BandwidthSpec | None = None,
) -> QUBOModel:
    slots = int(config["slots"])
    edge_count = int(config["edge_count"])
    edge_capacity = int(config["edge_capacity"])
    penalties = dict(penalties) if penalties is not None else default_penalties(tasks, feasible, costs)

    # --- 1. assignment variables ---
    var_index: dict[AssignmentKey, int] = {}
    index_var: dict[int, Any] = {}
    for task in tasks:
        for destination, slot in feasible[task.id]:
            key = (task.id, destination, slot)
            var_index[key] = len(var_index)
            index_var[var_index[key]] = key
    n_assignment = len(var_index)

    task_by_id = {task.id: task for task in tasks}

    def duration_of(task_id: int, destination: str, slot: int) -> int:
        return int(costs[(task_id, destination, slot)].get("duration", 1))

    # --- 2. slack variables: local ---
    drones = sorted({task.drone_id for task in tasks})
    local_capacity = 1
    local_nbits = slack_bit_count(local_capacity)
    slack_index: dict[SlackKey, int] = {}
    capacity_by_cell: dict[tuple[str, int, int], int] = {}
    nbits_by_cell: dict[tuple[str, int, int], int] = {}
    next_index = n_assignment
    for drone_id in drones:
        for slot in range(slots):
            cell = ("local", drone_id, slot)
            capacity_by_cell[cell] = local_capacity
            nbits_by_cell[cell] = local_nbits
            for bit in range(local_nbits):
                slack_index[("local", drone_id, slot, bit)] = next_index
                index_var[next_index] = ("local", drone_id, slot, bit)
                next_index += 1
    n_slack_local = next_index - n_assignment

    # --- 3. slack variables: edge ---
    edge_nbits = slack_bit_count(edge_capacity)
    start_edge = next_index
    for edge_id in range(edge_count):
        for slot in range(slots):
            cell = ("edge", edge_id, slot)
            capacity_by_cell[cell] = edge_capacity
            nbits_by_cell[cell] = edge_nbits
            for bit in range(edge_nbits):
                slack_index[("edge", edge_id, slot, bit)] = next_index
                index_var[next_index] = ("edge", edge_id, slot, bit)
                next_index += 1
    n_slack_edge = next_index - start_edge

    # --- 4. slack variables: bandwidth (optional) ---
    start_bw = next_index
    if bandwidth is not None:
        for (edge_id, slot), cap in bandwidth.capacity.items():
            nbits = slack_bit_count(int(cap))
            cell = ("bw", edge_id, slot)
            capacity_by_cell[cell] = int(cap)
            nbits_by_cell[cell] = nbits
            for bit in range(nbits):
                slack_index[("bw", edge_id, slot, bit)] = next_index
                index_var[next_index] = ("bw", edge_id, slot, bit)
                next_index += 1
    n_slack_bw = next_index - start_bw

    linear: dict[int, float] = {}
    quadratic: dict[tuple[int, int], float] = {}
    constant = 0.0

    # --- Q_cost ---
    for key, idx in var_index.items():
        task_id, destination, slot = key
        linear[idx] = linear.get(idx, 0.0) + float(costs[key]["objective"])

    # --- Q_hot: A * sum_i (1 - sum_{(j,k) in Omega_i} x_ijk)^2 ---
    A = penalties["A"]
    for task in tasks:
        terms = [(var_index[(task.id, d, s)], -1.0) for d, s in feasible[task.id]]
        constant += _add_square_penalty(linear, quadratic, A, terms, 1.0)

    # --- Q_loc: M_loc * sum_{d,k} (sum_i c_i x_{i,local,k in interval} + slack - C_loc_dk)^2 ---
    M_loc = penalties["M_loc"]
    for drone_id in drones:
        for slot in range(slots):
            cell = ("local", drone_id, slot)
            terms: list[tuple[int, float]] = []
            for task in tasks:
                if task.drone_id != drone_id:
                    continue
                for destination, option_slot in feasible[task.id]:
                    if destination != "local":
                        continue
                    duration = duration_of(task.id, destination, option_slot)
                    if option_slot <= slot < option_slot + duration:
                        terms.append((var_index[(task.id, destination, option_slot)], 1.0))  # c_i = 1
            for bit in range(local_nbits):
                terms.append((slack_index[("local", drone_id, slot, bit)], float(2**bit)))
            constant += _add_square_penalty(linear, quadratic, M_loc, terms, -float(local_capacity))

    # --- Q_edge: M_edge * sum_{e,k} (sum_i c_i x_{i,e,k in interval} + slack - C_edge_ek)^2 ---
    M_edge = penalties["M_edge"]
    for edge_id in range(edge_count):
        edge_name = f"edge_{edge_id}"
        for slot in range(slots):
            terms = []
            for task in tasks:
                for destination, option_slot in feasible[task.id]:
                    if destination != edge_name:
                        continue
                    duration = duration_of(task.id, destination, option_slot)
                    if option_slot <= slot < option_slot + duration:
                        terms.append((var_index[(task.id, destination, option_slot)], 1.0))
            for bit in range(edge_nbits):
                terms.append((slack_index[("edge", edge_id, slot, bit)], float(2**bit)))
            constant += _add_square_penalty(linear, quadratic, M_edge, terms, -float(edge_capacity))

    # --- Q_bw: M_bw * sum_{e,k} (sum_i s_i x_{i,e,k in interval} + slack - C_bw_ek)^2 ---
    if bandwidth is not None:
        M_bw = penalties["M_bw"]
        for (edge_id, slot), cap in bandwidth.capacity.items():
            edge_name = f"edge_{edge_id}"
            nbits = nbits_by_cell[("bw", edge_id, slot)]
            terms = []
            for task in tasks:
                s_i = bandwidth.size.get(task.id, 0.0)
                if s_i == 0.0:
                    continue
                for destination, option_slot in feasible[task.id]:
                    if destination != edge_name:
                        continue
                    duration = duration_of(task.id, destination, option_slot)
                    if option_slot <= slot < option_slot + duration:
                        terms.append((var_index[(task.id, destination, option_slot)], s_i))
            for bit in range(nbits):
                terms.append((slack_index[("bw", edge_id, slot, bit)], float(2**bit)))
            constant += _add_square_penalty(linear, quadratic, M_bw, terms, -float(cap))

    penalties = dict(penalties)
    penalties["_capacity"] = capacity_by_cell
    penalties["_nbits"] = nbits_by_cell

    return QUBOModel(
        n_assignment=n_assignment,
        n_slack_local=n_slack_local,
        n_slack_edge=n_slack_edge,
        n_slack_bw=n_slack_bw,
        var_index=var_index,
        slack_index=slack_index,
        linear=linear,
        quadratic=quadratic,
        constant=constant,
        penalties=penalties,
        index_var=index_var,
    )


def assignment_to_u(
    model: QUBOModel,
    tasks,
    assignment: dict[int, tuple[str, int]],
    costs: dict[tuple[int, str, int], dict[str, Any]],
) -> list[int]:
    """Encode a capacity-feasible assignment into u=[x;z], choosing slack
    bits that exactly zero every satisfied capacity constraint. Raises
    ValueError if the assignment is not actually feasible."""
    u = [0] * model.n_total
    for task_id, (destination, slot) in assignment.items():
        u[model.var_index[(task_id, destination, slot)]] = 1

    task_by_id = {task.id: task for task in tasks}
    loads: dict[tuple[str, int, int], float] = {}
    for task_id, (destination, slot) in assignment.items():
        duration = int(costs[(task_id, destination, slot)].get("duration", 1))
        if destination == "local":
            resource_id = task_by_id[task_id].drone_id
            kind = "local"
        elif destination.startswith("edge_"):
            resource_id = int(destination.split("_")[1])
            kind = "edge"
        else:
            continue
        for t in range(slot, slot + duration):
            cell = (kind, resource_id, t)
            loads[cell] = loads.get(cell, 0.0) + 1.0

    for cell, capacity in model.penalties["_capacity"].items():
        kind, resource_id, slot = cell
        load = loads.get(cell, 0.0)
        remaining = capacity - load
        if remaining < 0:
            raise ValueError(f"assignment infeasible at {cell}: load {load} > capacity {capacity}")
        nbits = model.penalties["_nbits"][cell]
        remaining_int = int(round(remaining))
        if remaining_int > (2**nbits) - 1:
            raise ValueError(f"slack register too small at {cell}: needs {remaining_int}, max {2**nbits - 1}")
        for bit in range(nbits):
            if (remaining_int >> bit) & 1:
                u[model.slack_index[(kind, resource_id, slot, bit)]] = 1
    return u


def brute_force_minimize(model: QUBOModel) -> tuple[list[int], float]:
    """Exhaustive search over {0,1}^n_total. Only tractable for small n_total
    (intended for hand-built micro-instances, not full scenario configs)."""
    if model.n_total > 24:
        raise ValueError(f"n_total={model.n_total} too large for brute force (limit 24)")
    best_u: list[int] | None = None
    best_energy = math.inf
    for bits in itertools.product((0, 1), repeat=model.n_total):
        energy = model.energy(bits)
        if energy < best_energy:
            best_energy = energy
            best_u = list(bits)
    assert best_u is not None
    return best_u, best_energy
