"""Comparators of the paper on the common instance format.

Names follow the revised manuscript: Arrival, Cost, EDF, Priority (greedy
rules), Local (local search), SA (uniform proposals) and QFA (feasibility-biased
QUBO annealing).  ``EXACT`` is a certified reference, not a comparator.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from . import kernel
from .instance import BASE_PENALTY, Instance, evaluate

GREEDY = ("Arrival", "Cost", "EDF", "Priority")
METHODS = GREEDY + ("Local", "SA", "QFA")
T_START, T_END = 30.0, 0.03     # published temperatures, for costs of the order of 100 per task


def cooling(t_start: float) -> tuple[float, float]:
    """Start and end temperature; the end is always three decades below the start, as published."""
    return (T_START, T_END) if t_start == T_START else (t_start, t_start / 1000.0)


def _loads(inst: Instance):
    return inst.load_ptr, inst.load_cell, inst.load_amt, inst.cap


def _lexorder(*keys) -> np.ndarray:
    """Stable ordering by the given keys, most significant first; ties by task id."""
    return np.lexsort(tuple(reversed(keys))).astype(np.int64)


def run_greedy(inst: Instance, rule: str) -> np.ndarray:
    zero = np.zeros(inst.n_options)
    key1, key2 = inst.obj, zero
    if rule == "Arrival":
        order = _lexorder(inst.release)
    elif rule == "Cost":
        cheapest = np.minimum.reduceat(inst.obj, inst.opt_ptr[:-1])
        order = _lexorder(cheapest, inst.release)
    elif rule == "EDF":
        order = _lexorder(inst.deadline, inst.release)
        key1, key2 = inst.slot.astype(np.float64), inst.obj
    elif rule == "Priority":
        order = _lexorder(-inst.priority, inst.deadline, inst.release)
        width = np.diff(inst.opt_ptr)
        key1 = inst.obj / np.repeat(np.maximum(inst.priority, 1e-9), width)
    else:
        raise ValueError(rule)
    return kernel.greedy(inst.opt_ptr, order, key1, key2, *_loads(inst))


def run_local(inst: Instance, init: np.ndarray, penalty: np.ndarray, max_passes: int = 4):
    return kernel.local_search(inst.opt_ptr, inst.obj, inst.load_ptr, inst.load_cell, inst.load_amt, inst.cap,
                               inst.res, penalty, np.asarray(init, dtype=np.int64), max_passes)


def run_anneal(inst: Instance, init: np.ndarray, penalty: np.ndarray, seed: int, iterations: int, restarts: int,
               policy: str, full_eval: bool = True, instrument: bool = True,
               t_start: float = T_START, t_end: float = T_END, draws: int = kernel.SCAN):
    """``draws``: kernel.SCAN (published listing of the fitting options) or kernel.REJECTION (same law, cheaper)."""
    code = {"SA": kernel.UNIFORM, "QFA": kernel.BIASED}[policy]
    best, score, stats = kernel.anneal(
        inst.opt_ptr, inst.obj, inst.load_ptr, inst.load_cell, inst.load_amt, inst.cap, inst.res, penalty,
        np.asarray(init, dtype=np.int64), int(seed), int(iterations), int(restarts), code, t_start, t_end,
        full_eval, instrument, int(draws))
    return best, float(score), dict(zip(kernel.STAT_NAMES, (int(v) for v in stats)))


def solve_all(inst: Instance, seed: int, iterations: int, restarts: int = 3, penalty_scale: float = 1.0,
              sa_offset: int = 20_000, qfa_offset: int = 10_000, methods: tuple[str, ...] = METHODS,
              init_rule: str = "best", penalty: np.ndarray | None = None, t_start: float = T_START,
              full_eval: bool = True, same_time_ratio: float | None = None, draws: int = kernel.SCAN) -> dict[str, dict[str, Any]]:
    """Run the comparators under the published protocol and evaluate each result.

    ``init_rule='best'`` starts local search and both annealers from the cheapest
    of the four greedy schedules; ``'Arrival'`` starts them from arrival order.
    ``same_time_ratio`` adds ``SA_time``: SA with that many times the proposals, which
    is what SA completes in the run time of QFA (ratio measured beforehand).
    """
    pen = (BASE_PENALTY if penalty is None else np.asarray(penalty, dtype=np.float64)) * penalty_scale
    out: dict[str, dict[str, Any]] = {}
    starts: dict[str, np.ndarray] = {}
    for rule in GREEDY:
        t0 = time.perf_counter()
        starts[rule] = run_greedy(inst, rule)
        out[rule] = {"assignment": starts[rule], "runtime_s": time.perf_counter() - t0}
        out[rule].update(evaluate(inst, starts[rule], pen))
    chosen = min(GREEDY, key=lambda r: out[r]["energy"]) if init_rule == "best" else init_rule
    init = starts[chosen]
    if "Local" in methods:
        t0 = time.perf_counter()
        a, evals = run_local(inst, init, pen)
        out["Local"] = {"assignment": a, "runtime_s": time.perf_counter() - t0, "evaluations": int(evals)}
        out["Local"].update(evaluate(inst, a, pen))
    arms = [("SA", "SA", sa_offset, iterations), ("QFA", "QFA", qfa_offset, iterations)]
    if same_time_ratio is not None:
        arms.append(("SA_time", "SA", 30_000, round(iterations * same_time_ratio)))
    hot, cold = cooling(t_start)
    for name, policy, offset, steps in arms:
        if policy not in methods:
            continue
        t0 = time.perf_counter()
        a, _, stats = run_anneal(inst, init, pen, seed + offset, steps, restarts, policy, full_eval=full_eval, t_start=hot, t_end=cold, draws=draws)
        out[name] = {"assignment": a, "runtime_s": time.perf_counter() - t0, **stats}
        out[name].update(evaluate(inst, a, pen))
    for name in out:
        out[name]["init_rule"] = chosen
    return {name: row for name, row in out.items() if name in methods or name == "SA_time"}


# --------------------------------------------------------------------------- exact references

def exact_bnb(inst: Instance, upper: float = np.inf, node_limit: int = 50_000_000) -> dict[str, Any]:
    t0 = time.perf_counter()
    width = np.diff(inst.opt_ptr)
    order = _lexorder(width, -inst.priority, inst.deadline)
    opt_sorted = np.empty(inst.n_options, dtype=np.int64)
    for i in range(inst.n_tasks):
        a, b = inst.opt_ptr[i], inst.opt_ptr[i + 1]
        opt_sorted[a:b] = a + np.argsort(inst.obj[a:b], kind="stable")
    cheapest = np.minimum.reduceat(inst.obj, inst.opt_ptr[:-1])
    suffix = np.zeros(inst.n_tasks + 1)
    for d in range(inst.n_tasks - 1, -1, -1):
        suffix[d] = suffix[d + 1] + cheapest[order[d]]
    best, cost, nodes, done = kernel.branch_and_bound(
        inst.opt_ptr, order, opt_sorted, suffix, inst.obj, *_loads(inst), float(upper), node_limit)
    found = bool(best[0] >= 0)
    status = "optimal" if done and found else "infeasible" if done else "node_limit"
    return {"status": status, "cost": float(cost) if found else float("nan"), "assignment": best if found else None,
            "nodes": int(nodes), "runtime_s": time.perf_counter() - t0}


def undominated(inst: Instance) -> np.ndarray:
    """Options that can appear in an optimal schedule.

    When a task has an option that uses no capacitated cell, every other option of
    that task with an equal or higher cost is dominated: replacing it never raises
    the cost and only releases capacity.  Exact reduction, applied per task.
    """
    keep = np.ones(inst.n_options, dtype=bool)
    free = np.diff(inst.load_ptr) == 0
    for a, b in zip(inst.opt_ptr[:-1], inst.opt_ptr[1:]):
        candidates = np.flatnonzero(free[a:b])
        if len(candidates):
            best = candidates[np.argmin(inst.obj[a:b][candidates])]
            keep[a:b] = inst.obj[a:b] < inst.obj[a + best]
            keep[a + best] = True
    return np.flatnonzero(keep)


def constraint_matrix(inst: Instance, columns: np.ndarray):
    """Rows: one equality per task, then one capacity row per cell in use."""
    n, m = inst.n_tasks, len(columns)
    task_of = np.repeat(np.arange(n), np.diff(inst.opt_ptr))[columns]
    starts, counts = inst.load_ptr[columns], np.diff(inst.load_ptr)[columns]
    option_of = np.repeat(np.arange(m), counts)
    position = np.repeat(starts - np.concatenate([[0], np.cumsum(counts)[:-1]]), counts) + np.arange(counts.sum())
    cells, amounts = inst.load_cell[position], inst.load_amt[position].astype(np.float64)
    used = np.unique(cells)
    row_of = np.full(len(inst.cap), -1, dtype=np.int64)
    row_of[used] = n + np.arange(len(used))
    matrix = csr_matrix((np.concatenate([np.ones(m), amounts]),
                         (np.concatenate([task_of, row_of[cells]]), np.concatenate([np.arange(m), option_of]))),
                        shape=(n + len(used), m))
    lower = np.concatenate([np.ones(n), np.full(len(used), -np.inf)])
    upper = np.concatenate([np.ones(n), inst.cap[used].astype(np.float64)])
    return matrix, lower, upper, task_of


def affordable(inst: Instance, columns: np.ndarray, upper: float) -> np.ndarray:
    """Columns that a schedule of cost at most ``upper`` can use.

    Every other task costs at least its cheapest option, so an option that exceeds the cheapest one of its task by
    more than ``upper - sum of the cheapest options`` cannot appear in such a schedule.  Exact when ``upper`` is the
    cost of a feasible schedule: the optimum costs no more than that."""
    cheapest = np.minimum.reduceat(inst.obj, inst.opt_ptr[:-1])
    task_of = np.repeat(np.arange(inst.n_tasks), np.diff(inst.opt_ptr))[columns]
    room = upper - cheapest.sum() + 1e-6 * max(1.0, abs(upper))
    return columns[inst.obj[columns] - cheapest[task_of] <= room]


def exact_milp(inst: Instance, time_limit: float = 60.0, relax: bool = False, upper: float | None = None) -> dict[str, Any]:
    """Hard-capacity MILP solved by HiGHS.  ``optimal`` means zero requested gap.

    ``upper``: cost of a known feasible schedule; columns that no schedule of that cost can use are left out."""
    t0 = time.perf_counter()
    columns = undominated(inst)
    if upper is not None:
        columns = affordable(inst, columns, upper)
    matrix, lower, upper, task_of = constraint_matrix(inst, columns)
    result = milp(inst.obj[columns], integrality=np.zeros(len(columns)) if relax else np.ones(len(columns)),
                  bounds=Bounds(0.0, 1.0), constraints=LinearConstraint(matrix, lower, upper),
                  options={"time_limit": float(time_limit), "mip_rel_gap": 0.0})
    runtime = time.perf_counter() - t0
    names = {0: "optimal", 1: "time_limit", 2: "infeasible", 3: "unbounded", 4: "other"}
    row: dict[str, Any] = {"status": names.get(result.status, "other"), "runtime_s": runtime, "cost": float("nan"),
                           "bound": float("nan"), "mip_gap": float("nan"), "nodes": -1, "columns": len(columns), "assignment": None}
    if getattr(result, "mip_dual_bound", None) is not None:
        row["bound"] = float(result.mip_dual_bound)
    if getattr(result, "mip_gap", None) is not None:
        row["mip_gap"] = float(result.mip_gap)
    if getattr(result, "mip_node_count", None) is not None:
        row["nodes"] = int(result.mip_node_count)
    if result.x is None:
        return row
    if relax:
        row["cost"] = row["bound"] = float(result.fun)
        row["integral"] = bool(np.all(np.minimum(result.x, 1 - result.x) < 1e-6))
        return row
    pick = np.full(inst.n_tasks, -1, dtype=np.int64)
    chosen = np.flatnonzero(result.x > 0.5)
    pick[task_of[chosen]] = columns[chosen]
    if np.any(pick < 0) or len(chosen) != inst.n_tasks:
        row["status"] = "rounding_failed"
        return row
    check = evaluate(inst, pick)
    row["assignment"], row["cost"] = pick, check["cost"]
    if not check["feasible"]:
        row["status"] = "rounding_failed"
    return row


def exchange_bound(inst: Instance) -> float:
    """Smallest capacity weight that provably makes every minimiser feasible.

    If each task has an option that uses no capacitated cell (the uncapacitated
    cloud), moving one task out of a violated cell to that option lowers the
    squared excess by at least one unit and raises the cost by at most
    ``cheapest uncapacitated option - cheapest option``.  Any weight strictly above
    the maximum of that difference over tasks therefore rules out infeasible
    minimisers.  Returns inf when some task has no uncapacitated option.
    """
    free = np.diff(inst.load_ptr) == 0
    worst = 0.0
    for a, b in zip(inst.opt_ptr[:-1], inst.opt_ptr[1:]):
        mask = free[a:b]
        if not mask.any():
            return float("inf")
        worst = max(worst, float(inst.obj[a:b][mask].min() - inst.obj[a:b].min()))
    return worst
