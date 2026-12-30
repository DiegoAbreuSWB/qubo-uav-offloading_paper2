"""E10 -- compact QAOA at 2-8 qubits and ansatz depths r = 1, 2, 3.

Instances: the 35 published ones, selected by the published rule (first five seeds
per main scenario whose arrival-order schedule contains a conflict pair).

* ``full_range``: every depth is optimised in the same way (same random starts, same
  cap on evaluations) with beta over its whole period and gamma up to 4 pi.  Used for
  every conclusion.  gamma has no common period; ``range_check`` extends it at r=1.
* ``first_submission``: the published procedure with its unchanged code, noise-free
  only.  Its r=1 grid covers half of the period of beta, which changes the result.

The angles are optimised once per distinct Hamiltonian and depth and stored in
``05_runs/E10_angles``; instances with the same Hamiltonian share them.

Usage: python -m batteries.e10_qaoa --angles [--workers 5]
       python -m batteries.e10_qaoa          [--workers 3]
"""

from __future__ import annotations

import argparse
import functools
import math
import os
import time

for _name in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
from scipy.optimize import minimize

from uavsched import legacy_bridge as lb
from uavsched.runner import load_config, load_rows, run_jobs

CFG = load_config("E10")
PI = math.pi
TWO_QUBIT = ("cx", "ecr", "cz", "rzz")


def compact(scenario: str, seed: int) -> dict:
    """Surrogate of one instance, with its optimum decoded into a complete schedule."""
    cqb, base = lb.legacy("compact_conflict_qubo"), lb.legacy("run_article_extended_experiments")
    config = next(c for c in base.CONFIGS if c["name"] == scenario)
    tasks = base.generate_instance(config, seed)
    feasible, costs = base.build_costs(tasks, config)
    greedy, result = base.greedy_arrival(tasks, feasible, costs, config)
    qubo = cqb.build_compact_qubo_from_instance(tasks, feasible, costs, greedy, max_pairs=6, name=f"{scenario}_{seed}", config=config)
    table = cqb.all_costs(qubo)
    best = min(table, key=table.get)
    decoded = base.evaluate_assignment("decoded", cqb.decode_to_assignment(qubo, best, greedy), tasks, costs, config)
    before = base.evaluate_assignment("greedy", greedy, tasks, costs, config)
    return {"qubo": qubo, "greedy_cost": before["total_cost"], "decoded_change": decoded["total_cost"] - before["total_cost"],
            "decoded_feasible": bool(decoded["edge_overflow"] == 0 and decoded["local_overflow"] == 0), "optimum_bits": "".join(map(str, best))}


def pair_table(qubo) -> np.ndarray:
    """Cost of the four states of each pair; column index = low bit + 2 * critical bit."""
    rows = []
    for p in range(len(qubo.pairs)):
        h0, h1, j = qubo.linear[2 * p], qubo.linear[2 * p + 1], qubo.quadratic[(2 * p, 2 * p + 1)]
        rows.append([0.0, h0, h1, h0 + h1 + j])
    return np.array(rows)


def energies(qubo) -> np.ndarray:
    """Cost of every basis state; bit q of the index is qubit q (Qiskit order)."""
    index = np.arange(2 ** qubo.qubits)
    bits = (index[:, None] >> np.arange(qubo.qubits)) & 1
    value = qubo.constant + bits @ qubo.linear
    for (i, j), c in qubo.quadratic.items():
        value = value + c * bits[:, i] * bits[:, j]
    return value


def pair_probabilities(table: np.ndarray, scale: float, gammas, betas) -> np.ndarray:
    """Output distribution of every pair.  No term couples two pairs, so the state is their product."""
    state = np.full(table.shape, 0.5, dtype=np.complex128)
    for gamma, beta in zip(gammas, betas):
        state = state * np.exp(-1j * gamma * table / scale)
        c, s = math.cos(beta), -1j * math.sin(beta)
        a, b, d, e = state[:, 0], state[:, 1], state[:, 2], state[:, 3]
        a, b, d, e = c * a + s * b, s * a + c * b, c * d + s * e, s * d + c * e        # RX on the low qubit
        state = np.stack([c * a + s * d, c * b + s * e, s * a + c * d, s * b + c * e], axis=1)  # and on the critical one
    return np.abs(state) ** 2


def joint(pairs: np.ndarray) -> np.ndarray:
    """Distribution over all qubits from the per-pair distributions (pair 0 in the lowest bits)."""
    p = np.ones(1)
    for row in pairs:
        p = np.kron(row, p)
    return p


def close_to_best(values: np.ndarray, table: np.ndarray) -> int:
    """Starts within 1% of the cost range from the best one."""
    return int(np.sum(values - values.min() <= 0.01 * (table.max(axis=1).sum() - table.min(axis=1).sum())))


def optimise(table: np.ndarray, scale: float, depth: int, block: int = 0) -> dict:
    spec, rng = CFG["full_range"], np.random.default_rng([CFG["full_range"]["start_seed"], depth] + ([block] if block else []))
    top_g, top_b = CFG["angle_ranges"]["gamma_max_pi"] * PI, CFG["angle_ranges"]["beta_max_pi"] * PI
    t0, runs = time.perf_counter(), []
    for _ in range(spec["starts"]):
        x0 = np.concatenate([rng.uniform(0, top_g, depth), rng.uniform(0, top_b, depth)])
        r = minimize(lambda x: float((pair_probabilities(table, scale, x[:depth], x[depth:]) * table).sum()), x0, method="COBYLA",
                     options={"maxiter": spec["evaluations_per_start"], "rhobeg": spec["rhobeg"]})
        runs.append((float(r.fun), int(r.nfev), bool(r.success), r.x))
    best = min(runs, key=lambda r: r[0])
    values = np.array([r[0] for r in runs])
    return {"gammas": best[3][:depth].tolist(), "betas": best[3][depth:].tolist(), "expected": best[0], "evaluations": int(sum(r[1] for r in runs)),
            "start_values": values.tolist(), "converged_starts": int(sum(r[2] for r in runs)), "best_converged": best[2],
            "starts_within_1pct": close_to_best(values, table), "optimiser_s": time.perf_counter() - t0}


def canonical(table: np.ndarray) -> np.ndarray:
    """Pairs in a fixed order: equal Hamiltonians then give equal optimiser paths."""
    return table[np.lexsort(table.T[::-1])]


def hamiltonian_key(table: np.ndarray) -> str:
    return "|".join(",".join(f"{v:.9g}" for v in row[1:]) for row in canonical(table))


def angle_worker(job: dict) -> list[dict]:
    return [{"hamiltonian": job["hamiltonian"], "r": job["r"], "scale": job["scale"], "block": job["block"], **optimise(np.array(job["table"]), job["scale"], job["r"], job["block"])}]


def angle_jobs() -> list[dict]:
    battery, distinct = lb.legacy("run_qiskit_compact_conflict_battery"), {}
    for scenario, seed in CFG["instances"]:
        qubo = compact(scenario, seed)["qubo"]
        table = pair_table(qubo)
        distinct.setdefault(hamiltonian_key(table), {"table": canonical(table).tolist(), "scale": battery.normalization_scale(qubo)})
    jobs = [{"job": f"r{r}/{key}", "hamiltonian": key, "r": r, "block": 0, **spec} for r in sorted(CFG["depths"], reverse=True) for key, spec in distinct.items()]
    more = [{"job": f"r{x['r']}/{x['hamiltonian']}/block{b}", "hamiltonian": x["hamiltonian"], "r": x["r"], "block": b, **distinct[x["hamiltonian"]]}
            for x in CFG["full_range"]["extra_starts"]["cases"] for b in range(1, x["blocks"] + 1)]
    return jobs + more


@functools.lru_cache(maxsize=1)
def stored_angles() -> dict:
    """Best angles of every Hamiltonian and depth; blocks of additional starts are merged."""
    merged = {}
    for r in load_rows("E10_angles").to_dict("records"):
        r.pop("block", None)
        key = r["hamiltonian"], r["r"]
        if key in merged:
            old = merged[key]
            low = min(old, r, key=lambda x: x["expected"])
            values = old["start_values"] + r["start_values"]
            table = np.array([[0.0, *map(float, pair.split(","))] for pair in r["hamiltonian"].split("|")])
            r = {**low, "start_values": values, "starts_within_1pct": close_to_best(np.array(values), table), **{k: old[k] + r[k] for k in ("evaluations", "converged_starts", "optimiser_s")}}
        merged[key] = r
    return merged


def range_check(table: np.ndarray, scale: float) -> list[dict]:
    """Best r=1 grid point in boxes of increasing size, at the grid spacing of the first submission."""
    def cost(x):
        return float((pair_probabilities(table, scale, [x[0]], [x[1]]) * table).sum())

    out = []
    for g_pi, b_pi in CFG["range_check"]["boxes_pi"]:
        grid = [(cost((g, b)), g, b) for g in np.linspace(0, g_pi * PI, round(9 * g_pi) + 1) for b in np.linspace(0, b_pi * PI, round(36 * b_pi) + 1)]
        e, g, b = min(grid)
        r = minimize(cost, [g, b], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
        for kind, x in (("grid", (g, b)), ("refined", r.x)):
            p = pair_probabilities(table, scale, [x[0]], [x[1]])
            out.append({"box": f"{g_pi:g}x{b_pi:g}", "step": kind, "gamma": float(x[0]), "beta": float(x[1]), "expected_cost": cost(x), "success": float(np.prod(p[table == table.min(axis=1, keepdims=True)]))})
    return out


def summarise(p: np.ndarray, value: np.ndarray, valid: np.ndarray) -> dict:
    low, high = value.min(), value.max()
    return {"expected_cost": float(p @ value), "success": float(p[np.abs(value - low) < 1e-9].sum()), "surrogate_feasible": float(p[valid].sum()),
            "normalised_gap": float((p @ value - low) / (high - low)), "best_cost": float(value[p > 0].min()), "tv_to_uniform": float(0.5 * np.abs(p - 1 / len(p)).sum())}


@functools.lru_cache(maxsize=None)
def simulator(name: str):
    """Aer simulator, number of physical qubits and two-qubit errors of a backend snapshot (built once per process)."""
    from qiskit_aer import AerSimulator
    import qiskit_ibm_runtime.fake_provider as fake

    if name == "ideal":
        return AerSimulator(), None, {}, {}
    backend = getattr(fake, name)()
    gate = next(g for g in TWO_QUBIT if g in backend.target.operation_names)
    errors = {tuple(sorted(k)): v.error for k, v in backend.target[gate].items()}
    readout = {k[0]: v.error for k, v in backend.target["measure"].items()}
    return AerSimulator.from_backend(backend), int(backend.num_qubits), errors, readout


def sample(name: str, circuit, n: int, seed: int) -> tuple[np.ndarray, dict]:
    from qiskit import transpile

    sim, _, errors, readout = simulator(name)
    t0 = time.perf_counter()
    compiled = transpile(circuit, sim, optimization_level=CFG["transpiler"]["optimization_level"], seed_transpiler=seed)
    counts = sim.run(compiled, shots=CFG["shots"], seed_simulator=seed).result().get_counts()
    p = np.zeros(2 ** n)
    for key, c in counts.items():
        p[int(key.replace(" ", ""), 2)] += c / CFG["shots"]
    gates = [tuple(sorted(compiled.find_bit(q).index for q in i.qubits)) for i in compiled.data if i.operation.num_qubits == 2 and i.operation.name in TWO_QUBIT]
    info = {"transpiled_depth": compiled.depth(), "two_qubit_gates": len(gates), "run_s": time.perf_counter() - t0}
    if errors:
        measured = [compiled.find_bit(i.qubits[0]).index for i in compiled.data if i.operation.name == "measure"]
        worst = max(errors[g] for g in gates)
        if worst >= 0.5 and name != "FakeKyoto":
            raise RuntimeError(f"{name}: the layout uses a coupler with two-qubit error {worst}")
        info.update(couplers=sorted(set(gates)), max_two_qubit_error=worst, mean_two_qubit_error=float(np.mean([errors[g] for g in gates])), max_readout_error=max(readout[q] for q in measured))
    return p, info


def worker(job: dict) -> list[dict]:
    from qiskit.quantum_info import Statevector

    battery = lb.legacy("run_qiskit_compact_conflict_battery")
    found = compact(job["scenario"], job["seed"])
    qubo = found.pop("qubo")
    n, pairs, table, value, scale = qubo.qubits, len(qubo.pairs), pair_table(qubo), energies(qubo), battery.normalization_scale(qubo)
    index = np.arange(2 ** n)
    bits = (index[:, None] >> np.arange(n)) & 1
    valid = np.all(bits[:, 1::2] <= bits[:, 0::2], axis=1)  # the critical task enters only a vacated cell
    key = hamiltonian_key(table)
    base = {"instance": f"{job['scenario']}_{job['seed']}", "scenario": job["scenario"], "seed": job["seed"], "qubits": n, "pairs": pairs,
            "hamiltonian": key}
    rows = [{**base, "kind": "instance", **found, "optimum": float(value.min()), "worst": float(value.max()), "degeneracy": int((np.abs(value - value.min()) < 1e-9).sum()),
             "cross_pair_terms": sum(i // 2 != j // 2 for i, j in qubo.quadratic), "m_conf": qubo.m_conf, "scale": scale, "linear": qubo.linear.tolist(),
             "quadratic": [[int(i), int(j), float(c)] for (i, j), c in qubo.quadratic.items()]}]
    rows += [{**base, "kind": "range_check", "r": 1, **r} for r in range_check(canonical(table), scale)]
    uniform = np.full(2 ** n, 2.0 ** -n)
    rows.append({**base, "kind": "uniform_exact", "backend": "uniform", **summarise(uniform, value, valid)})
    for s in CFG["sampling_seeds"]:
        draws = np.random.default_rng([s, job["index"]]).multinomial(CFG["shots"], uniform) / CFG["shots"]
        rows.append({**base, "kind": "uniform_sampled", "backend": "uniform", "sampling_seed": s, "shots": CFG["shots"], **summarise(draws, value, valid)})

    cqb = lb.legacy("compact_conflict_qubo")
    costs, start = cqb.all_costs(qubo), (0.0, 0.0)
    for depth in CFG["depths"]:
        t0 = time.perf_counter()
        gammas, betas, expected = battery.optimize_qaoa_depth(qubo, costs, depth, *start)
        if depth == 1:
            start = (gammas[0], betas[0])
        p = joint(pair_probabilities(table, scale, gammas, betas))
        rows.append({**base, "kind": "statevector", "protocol": "first_submission", "r": depth, "backend": "ideal", **summarise(p, value, valid), "gammas": [float(g) for g in gammas], "betas": [float(b) for b in betas],
                     "expected": float(expected), "optimiser_s": time.perf_counter() - t0})
        chosen = {k: v for k, v in stored_angles()[key, depth].items() if k not in ("job", "hamiltonian", "r")}
        assert abs(chosen.pop("scale") - scale) < 1e-12
        per_pair = pair_probabilities(table, scale, chosen["gammas"], chosen["betas"])
        p = joint(per_pair)
        reference = Statevector.from_instruction(battery.build_qaoa_circuit(qubo, chosen["gammas"], chosen["betas"], measure=False)).probabilities()
        rows.append({**base, "kind": "statevector", "protocol": "full_range", "r": depth, "backend": "ideal", **summarise(p, value, valid), **chosen, "max_abs_error_vs_qiskit": float(np.abs(p - reference).max()),
                     "pair_success": [float(q[t == t.min()].sum()) for q, t in zip(per_pair, table)]})
        circuit = battery.build_qaoa_circuit(qubo, chosen["gammas"], chosen["betas"], measure=True)
        for name in CFG["backends"]:
            physical = simulator(name)[1]
            if physical is not None and physical < n:
                rows.append({**base, "kind": "not_compatible", "protocol": "full_range", "r": depth, "backend": name, "backend_qubits": physical})
                continue
            for s in CFG["sampling_seeds"]:
                q, info = sample(name, circuit, n, s)
                rows.append({**base, "kind": "sampled", "protocol": "full_range", "r": depth, "backend": name, "backend_qubits": physical, "sampling_seed": s, "shots": CFG["shots"], **info, **summarise(q, value, valid)})
    return rows


def build_jobs() -> list[dict]:
    return [{"job": f"{scenario}_{seed}", "scenario": scenario, "seed": seed, "index": i} for i, (scenario, seed) in enumerate(CFG["instances"])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--angles", action="store_true", help="optimise the angles (first step)")
    args = parser.parse_args()
    if args.angles:
        run_jobs("E10_angles", angle_jobs(), angle_worker, workers=args.workers, config=CFG)
    else:
        run_jobs("E10", build_jobs(), worker, workers=args.workers, config=CFG)
