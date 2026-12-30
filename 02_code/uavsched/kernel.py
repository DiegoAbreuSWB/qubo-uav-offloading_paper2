"""Compiled search kernels shared by every battery.

``anneal`` is a single implementation of the published annealing loop.  The
``policy`` argument is the only thing that differs between the two annealers of
the paper: ``UNIFORM`` (simulated annealing, SA) or ``BIASED`` (feasibility-
biased QUBO annealing, QFA).  Objective, weights, initial state, temperature
schedule, restarts, stopping rule and evaluation budget are the same code.

With ``full_eval=True`` every candidate is re-scored from scratch in the same
summation order as the published Python implementation, which makes the kernel
bit-compatible with the published results.  ``full_eval=False`` uses an O(1)
incremental score with the same final schedules.

``draws`` chooses how the biased proposal is drawn, not what it is.  The rule asks for
a uniform draw among the options of the task that fit.  ``draws=0`` lists them all, as
published; ``draws=64`` first tries uniform draws among all the options and keeps the
first one that fits, which has the same distribution and costs far less when a task has
many options.  The random stream differs, so single runs differ and their law does not.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from .pyrand import next_float, randbelow, seed_state

UNIFORM, BIASED = 0, 1
SCAN, REJECTION = 0, 64  # values of ``draws``

STAT_NAMES = (
    "proposals",               # moves proposed (all restarts)
    "infeasible_proposals",    # moved task would exceed a capacity, given the other tasks
    "infeasible_units",        # units of excess of those proposals, summed
    "infeasible_states",       # candidate states with any violated cell
    "accepted",
    "accepted_infeasible",     # accepted moves among infeasible_proposals
    "accepted_worse",          # accepted moves with a strictly higher energy
    "fallbacks",               # BIASED only: no capacity-feasible alternative existed
    "steps_from_infeasible",   # moves proposed while the current state was infeasible
    "best_at_proposal",        # proposal index at which the returned state was found
    "options_scanned",         # options inspected by the BIASED draw
)
N_STATS = len(STAT_NAMES)


@njit(cache=True)
def _apply(option, sign, load_ptr, load_cell, load_amt, cap, res, load, square):
    for p in range(load_ptr[option], load_ptr[option + 1]):
        c = load_cell[p]
        over = load[c] - cap[c]
        if over > 0:
            square[res[c]] -= over * over
        load[c] += sign * load_amt[p]
        over = load[c] - cap[c]
        if over > 0:
            square[res[c]] += over * over


@njit(cache=True)
def _excess(option, load_ptr, load_cell, load_amt, cap, load):
    """Units by which adding ``option`` would exceed the capacity of its cells."""
    total = 0
    for p in range(load_ptr[option], load_ptr[option + 1]):
        c = load_cell[p]
        before = max(0, load[c] - cap[c])
        after = max(0, load[c] + load_amt[p] - cap[c])
        if load[c] + load_amt[p] > cap[c]:
            total += max(1, after - before)
    return total


@njit(cache=True)
def _fits(option, load_ptr, load_cell, load_amt, cap, load):
    for p in range(load_ptr[option], load_ptr[option + 1]):
        c = load_cell[p]
        if load[c] + load_amt[p] > cap[c]:
            return False
    return True


@njit(cache=True)
def _draw_fitting(rng, lo, m, old, load_ptr, load_cell, load_amt, cap, load, pool, draws):
    """Uniform draw among the options of a task, other than ``old``, that fit; -1 when none fits.

    At most ``draws`` uniform draws among all the other options, keeping the first that fits; then the list of the
    fitting ones.  In both steps every fitting option is equally likely.  Also returns the options inspected."""
    for k in range(draws):
        o = lo + randbelow(rng, m - 1)
        if o >= old:
            o += 1
        if _fits(o, load_ptr, load_cell, load_amt, cap, load):
            return o, k + 1
    count = 0
    for o in range(lo, lo + m):
        if o != old and _fits(o, load_ptr, load_cell, load_amt, cap, load):
            pool[count] = o
            count += 1
    return (pool[randbelow(rng, count)] if count > 0 else -1), draws + m - 1


@njit(cache=True)
def _score(cost, square, pen):
    total = cost
    for family in range(len(pen)):
        total += pen[family] * square[family]
    return total


@njit(cache=True, nogil=True)
def anneal(opt_ptr, obj, load_ptr, load_cell, load_amt, cap, res, pen, init, seed, iterations, restarts,
           policy, t_start, t_end, full_eval, instrument, draws):
    n = len(opt_ptr) - 1
    rng = seed_state(seed)
    stats = np.zeros(N_STATS, dtype=np.int64)
    load = np.zeros(len(cap), dtype=np.int64)
    square = np.zeros(len(pen), dtype=np.int64)
    cur = np.empty(n, dtype=np.int64)
    best = init.copy()
    best_score = np.inf
    widest = 0
    for i in range(n):
        widest = max(widest, opt_ptr[i + 1] - opt_ptr[i])
    pool = np.empty(widest, dtype=np.int64)

    for restart in range(restarts):
        if restart == 0:
            cur[:] = init
        else:
            for i in range(n):
                cur[i] = opt_ptr[i] + randbelow(rng, opt_ptr[i + 1] - opt_ptr[i])
        load[:] = 0
        square[:] = 0
        cost = 0.0
        for i in range(n):
            _apply(cur[i], 1, load_ptr, load_cell, load_amt, cap, res, load, square)
            cost += obj[cur[i]]
        score = _score(cost, square, pen)
        rbest = cur.copy()
        rbest_score = score
        rbest_at = restart * iterations

        for step in range(iterations):
            progress = step / max(1, iterations - 1)
            temperature = t_start * ((t_end / t_start) ** progress)
            i = randbelow(rng, n)
            lo, m, old = opt_ptr[i], opt_ptr[i + 1] - opt_ptr[i], cur[i]
            if m < 2:
                continue
            if instrument:
                stats[0] += 1
                if square[0] + square[1] + square[2] > 0:
                    stats[8] += 1
            _apply(old, -1, load_ptr, load_cell, load_amt, cap, res, load, square)
            new = -1
            if policy == BIASED:
                new, seen = _draw_fitting(rng, lo, m, old, load_ptr, load_cell, load_amt, cap, load, pool, draws)
                if instrument:
                    stats[10] += seen
                    if new < 0:
                        stats[7] += 1
            if new < 0:
                new = lo + randbelow(rng, m - 1)
                if new >= old:
                    new += 1
            excess = 0
            if instrument:
                excess = _excess(new, load_ptr, load_cell, load_amt, cap, load)
                if excess > 0:
                    stats[1] += 1
                    stats[2] += excess
            _apply(new, 1, load_ptr, load_cell, load_amt, cap, res, load, square)
            if instrument and square[0] + square[1] + square[2] > 0:
                stats[3] += 1
            if full_eval:
                new_cost = 0.0
                for t in range(n):
                    new_cost += obj[new] if t == i else obj[cur[t]]
            else:
                new_cost = cost - obj[old] + obj[new]
            new_score = _score(new_cost, square, pen)
            delta = new_score - score
            if not full_eval and abs(delta) < 1e-9:
                delta = 0.0
            if delta <= 0 or next_float(rng) < math.exp(-delta / max(temperature, 1e-12)):
                if instrument:
                    stats[4] += 1
                    if excess > 0:
                        stats[5] += 1
                    if delta > 0:
                        stats[6] += 1
                cur[i] = new
                cost = new_cost
                score = new_score
                if score < rbest_score:
                    rbest[:] = cur
                    rbest_score = score
                    rbest_at = restart * iterations + step + 1
            else:
                _apply(new, -1, load_ptr, load_cell, load_amt, cap, res, load, square)
                _apply(old, 1, load_ptr, load_cell, load_amt, cap, res, load, square)

        if rbest_score < best_score:
            best[:] = rbest
            best_score = rbest_score
            stats[9] = rbest_at
    return best, best_score, stats


@njit(cache=True, nogil=True)
def greedy(opt_ptr, order, key1, key2, load_ptr, load_cell, load_amt, cap):
    """List scheduling: visit tasks in ``order`` and take the first option, by
    (key1, key2, listing order), that fits the remaining capacity.  When none
    fits, the first option by the same keys is taken and the schedule becomes
    infeasible; this is recorded by the evaluation, never hidden."""
    n = len(opt_ptr) - 1
    load = np.zeros(len(cap), dtype=np.int64)
    out = np.empty(n, dtype=np.int64)
    for i in order:
        chosen, first = -1, -1
        for o in range(opt_ptr[i], opt_ptr[i + 1]):
            if first < 0 or key1[o] < key1[first] or (key1[o] == key1[first] and key2[o] < key2[first]):
                first = o
            if chosen >= 0 and not (key1[o] < key1[chosen] or (key1[o] == key1[chosen] and key2[o] < key2[chosen])):
                continue
            if _fits(o, load_ptr, load_cell, load_amt, cap, load):
                chosen = o
        pick = chosen if chosen >= 0 else first
        out[i] = pick
        for p in range(load_ptr[pick], load_ptr[pick + 1]):
            load[load_cell[p]] += load_amt[p]
    return out


@njit(cache=True, nogil=True)
def local_search(opt_ptr, obj, load_ptr, load_cell, load_amt, cap, res, pen, init, max_passes):
    """Best-improvement reassignment of one task at a time, ``max_passes`` sweeps."""
    n = len(opt_ptr) - 1
    cur = init.copy()
    load = np.zeros(len(cap), dtype=np.int64)
    square = np.zeros(len(pen), dtype=np.int64)
    cost = 0.0
    for i in range(n):
        _apply(cur[i], 1, load_ptr, load_cell, load_amt, cap, res, load, square)
        cost += obj[cur[i]]
    score = _score(cost, square, pen)
    evaluations = 0
    for _ in range(max_passes):
        improved = False
        for i in range(n):
            old = cur[i]
            pick, pick_score, pick_cost = old, score, cost
            _apply(old, -1, load_ptr, load_cell, load_amt, cap, res, load, square)
            for o in range(opt_ptr[i], opt_ptr[i + 1]):
                if o == old:
                    continue
                _apply(o, 1, load_ptr, load_cell, load_amt, cap, res, load, square)
                c = cost - obj[old] + obj[o]
                s = _score(c, square, pen)
                evaluations += 1
                if s + 1e-9 < pick_score:
                    pick, pick_score, pick_cost = o, s, c
                _apply(o, -1, load_ptr, load_cell, load_amt, cap, res, load, square)
            _apply(pick, 1, load_ptr, load_cell, load_amt, cap, res, load, square)
            if pick != old:
                cur[i] = pick
                score, cost = pick_score, pick_cost
                improved = True
        if not improved:
            break
    return cur, evaluations


@njit(cache=True, nogil=True)
def branch_and_bound(opt_ptr, order, opt_sorted, min_suffix, obj, load_ptr, load_cell, load_amt, cap,
                     upper, node_limit):
    """Depth-first enumeration with hard capacities and a relaxed-cost bound.

    Independent of the MILP: it never builds a linear program.  Returns the best
    feasible assignment, its cost, the number of nodes and whether the search
    finished (a truncated run is not a certificate).
    """
    n = len(opt_ptr) - 1
    load = np.zeros(len(cap), dtype=np.int64)
    choice = np.full(n, -1, dtype=np.int64)
    cursor = np.zeros(n + 1, dtype=np.int64)
    partial = np.zeros(n + 1, dtype=np.float64)
    best = np.full(n, -1, dtype=np.int64)
    best_cost = upper
    nodes = 0
    depth = 0
    cursor[0] = opt_ptr[order[0]]
    while depth >= 0:
        if depth == n:
            if partial[n] < best_cost - 1e-9:
                best_cost = partial[n]
                best[:] = choice
            depth -= 1
            last = choice[order[depth]]
            for p in range(load_ptr[last], load_ptr[last + 1]):
                load[load_cell[p]] -= load_amt[p]
            continue
        i = order[depth]
        advanced = False
        while cursor[depth] < opt_ptr[i + 1]:
            o = opt_sorted[cursor[depth]]
            cursor[depth] += 1
            if partial[depth] + obj[o] + min_suffix[depth + 1] >= best_cost - 1e-9:
                cursor[depth] = opt_ptr[i + 1]  # options are sorted by cost: the rest cannot help
                break
            if not _fits(o, load_ptr, load_cell, load_amt, cap, load):
                continue
            nodes += 1
            if nodes > node_limit:
                return best, best_cost, nodes, False
            for p in range(load_ptr[o], load_ptr[o + 1]):
                load[load_cell[p]] += load_amt[p]
            choice[i] = o
            partial[depth + 1] = partial[depth] + obj[o]
            depth += 1
            if depth < n:
                cursor[depth] = opt_ptr[order[depth]]
            advanced = True
            break
        if not advanced:
            depth -= 1
            if depth >= 0:
                last = choice[order[depth]]
                for p in range(load_ptr[last], load_ptr[last + 1]):
                    load[load_cell[p]] -= load_amt[p]
    return best, best_cost, nodes, True
