"""Explicit slack-expanded QUBO for the common instance format.

    Q(u) = Q_cost(x) + A * sum_i (1 - sum_o x_io)^2
         + sum_cells M_family * (sum_o load_o,cell x_o + slack_cell - C_cell)^2

``u = [x; z]``: one binary per option (listing order), then the slack bits of
each cell in use, least significant first.  Unlike the published builder, which
fixes unit demand and unit local capacity, loads and capacities are arbitrary
non-negative integers and the uplink is counted in *every* slot an upload
occupies, exactly as in the heuristics and in the MILP.

The explicit matrix is only meant for micro-instances.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .instance import Instance


def slack_bits(capacity: int) -> int:
    """Fewest bits whose binary expansion reaches every value in [0, capacity]."""
    return int(capacity).bit_length()


@dataclass
class Qubo:
    linear: np.ndarray
    quadratic: np.ndarray   # strictly upper triangular
    constant: float
    n_x: int
    cells: list             # [(cell index, first slack variable, number of bits)]

    @property
    def n(self) -> int:
        return len(self.linear)

    def energy(self, u: np.ndarray) -> np.ndarray:
        u = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return self.constant + u @ self.linear + np.einsum("bi,ij,bj->b", u, self.quadratic, u)


def build(inst: Instance, one_hot: float, capacity: np.ndarray) -> Qubo:
    """``one_hot`` is A; ``capacity`` holds M per family (edge, local, uplink)."""
    n_x = inst.n_options
    used = np.unique(inst.load_cell)
    cells, n = [], n_x
    for c in used:
        bits = slack_bits(int(inst.cap[c]))
        cells.append((int(c), n, bits))
        n += bits
    linear, quadratic, constant = np.zeros(n), np.zeros((n, n)), 0.0
    linear[:n_x] += inst.obj

    def add_square(indices, coefficients, offset, weight):
        nonlocal constant
        constant += weight * offset * offset
        for a, (i, ci) in enumerate(zip(indices, coefficients)):
            linear[i] += weight * (ci * ci + 2.0 * offset * ci)
            for j, cj in zip(indices[a + 1:], coefficients[a + 1:]):
                quadratic[min(i, j), max(i, j)] += 2.0 * weight * ci * cj

    for a, b in zip(inst.opt_ptr[:-1], inst.opt_ptr[1:]):
        add_square(list(range(a, b)), [1.0] * int(b - a), -1.0, one_hot)
    option_of = np.repeat(np.arange(n_x), np.diff(inst.load_ptr))
    for c, first, bits in cells:
        touching = np.flatnonzero(inst.load_cell == c)
        indices = [int(option_of[p]) for p in touching] + [first + r for r in range(bits)]
        coefficients = [float(inst.load_amt[p]) for p in touching] + [float(2 ** r) for r in range(bits)]
        add_square(indices, coefficients, -float(inst.cap[c]), float(capacity[inst.res[c]]))
    return Qubo(linear, quadratic, constant, n_x, cells)


def size(inst: Instance) -> dict[str, int]:
    """Variable counts, with slack registers for every structural cell (as in the manuscript)."""
    slack = sum(slack_bits(int(c)) for c in inst.cap)
    return {"assignment": inst.n_options, "slack": slack, "total": inst.n_options + slack}


def best_slack(inst: Instance, model: Qubo, assignment: np.ndarray) -> np.ndarray:
    """Full vector ``u`` for one option per task with the slack that minimises each residual."""
    u = np.zeros(model.n)
    u[np.asarray(assignment)] = 1.0
    load = np.zeros(len(inst.cap), dtype=np.int64)
    for o in assignment:
        a, b = inst.load_ptr[o], inst.load_ptr[o + 1]
        np.add.at(load, inst.load_cell[a:b], inst.load_amt[a:b])
    for c, first, bits in model.cells:
        value = max(0, int(inst.cap[c]) - int(load[c]))
        for r in range(bits):
            u[first + r] = (value >> r) & 1
    return u


def decode(inst: Instance, model: Qubo, u: np.ndarray) -> np.ndarray | None:
    """Selected options, or None when some task does not have exactly one."""
    chosen = np.flatnonzero(np.asarray(u[: model.n_x]) > 0.5)
    task_of = np.repeat(np.arange(inst.n_tasks), np.diff(inst.opt_ptr))[chosen]
    if len(chosen) != inst.n_tasks or len(np.unique(task_of)) != inst.n_tasks:
        return None
    return chosen[np.argsort(task_of)]


def brute_force(model: Qubo, limit: int = 24) -> tuple[float, list[np.ndarray]]:
    """Global minimum and all minimisers by enumerating every binary vector.

    Uses a split into high and low halves so that 2**24 states fit in memory.
    """
    if model.n > limit:
        raise ValueError(f"{model.n} variables exceed the enumeration limit of {limit}")
    low = model.n // 2
    high = model.n - low
    bits_low = ((np.arange(2 ** low)[:, None] >> np.arange(low)) & 1).astype(np.float64)
    bits_high = ((np.arange(2 ** high)[:, None] >> np.arange(high)) & 1).astype(np.float64)
    q = model.quadratic
    e_low = bits_low @ model.linear[:low] + np.einsum("bi,ij,bj->b", bits_low, q[:low, :low], bits_low)
    e_high = bits_high @ model.linear[low:] + np.einsum("bi,ij,bj->b", bits_high, q[low:, low:], bits_high)
    cross = bits_low @ q[:low, low:]
    best, states = np.inf, []
    for h in range(2 ** high):
        energies = e_low + e_high[h] + cross @ bits_high[h]
        m = energies.min()
        if m < best - 1e-9:
            best, states = float(m), []
        if m <= best + 1e-9:
            for l in np.flatnonzero(energies <= best + 1e-9):
                states.append(np.concatenate([bits_low[l], bits_high[h]]))
    return best + model.constant, states
