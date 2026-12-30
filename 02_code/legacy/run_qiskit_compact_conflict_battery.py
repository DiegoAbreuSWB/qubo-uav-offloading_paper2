"""Compact-QAOA battery.

Compact QUBO instances are derived from real, solved scenario instances
via compact_conflict_qubo.build_compact_qubo_from_instance -- using a
critical_gain>0 filter, no arbitrary cross-pair coupling, and
capacity-aware low_next_best selection (see that module's docstring for
the full derivation) -- rather than synthesized.

Baselines/metrics, all computed from the exact statevector distribution
(no shot noise) unless noted:
- uniform random sampling baseline (accounts for optimum degeneracy);
- expected energy E[C];
- normalized optimality gap (E[C]-C_opt)/(C_worst-C_opt) -- a raw
  "approximation ratio" (achieved/optimal) is not meaningful here because
  compact-QUBO costs are shifted differences, not non-negative MaxCut-style
  weights, so this range-normalized form is used instead;
- near-optimal probability at 1%/5%/10% of the cost range;
- best-of-N (always reported alongside the metrics above, never
  in isolation -- 2048 shots make "found the optimum at least once" a
  permissive metric on its own).

Depth sensitivity (p=1,2,3): grid search stays exact and
19x19 only for p=1 (already 361 evaluations; a naive grid is
19^(2p) and becomes impractical for p>1). p=2/3 initialize every
layer from the p=1 grid optimum and refine with SciPy's COBYLA on the
exact statevector expected cost -- still deterministic given a fixed
seed and starting point, still no shot noise during optimization. Run
only on the smaller instances (<=2 conflict pairs) to keep runtime
bounded; documented, not a silent gap.

INSTANCES is built by select_instances() below: a documented,
pre-registered rule (first INSTANCES_PER_SCENARIO valid seeds per
scenario, in increasing seed order, across all seven main scenarios) that
depends only on whether a real conflict exists, never on how QAOA
performs on it -- this keeps the instance selection independent of the
"QAOA(p=1) < random" result being measured, rather than a hand-picked
convenience subset.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import qiskit
import qiskit_aer
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

import compact_conflict_qubo as cqb
import run_article_extended_experiments as base

OUTPUT_DIR = Path("outputs") / "qiskit_compact_conflict_battery"
FIGURES_DIR = OUTPUT_DIR / "figures"

CONFIG_BY_NAME = {c["name"]: c for c in base.CONFIGS}

# Inclusion rule fixed before looking at any QAOA result (selection
# depends only on whether extract_conflict_pairs finds a real conflict,
# never on how QAOA performs on that instance): for each of the seven
# main scenarios, in increasing seed order starting from that scenario's
# own seed base (matching every other battery in this project), take the
# first INSTANCES_PER_SCENARIO seeds whose myopic solution yields at
# least one genuine conflict pair.
# INSTANCES_PER_SCENARIO=5 keeps the full battery (all backends x all
# instances, plus depth sensitivity on the <=2-pair ones) tractable as a
# background run, without requiring literally every seed of every
# scenario.
INSTANCES_PER_SCENARIO = 5


def select_instances() -> list[tuple[str, int]]:
    selected: list[tuple[str, int]] = []
    for config_index, config in enumerate(base.CONFIGS):
        found = 0
        offset = 0
        while found < INSTANCES_PER_SCENARIO and offset < 50:  # 50: this scenario's own seed budget elsewhere in the project
            seed = 50_000 + config_index * 10_000 + offset
            tasks = base.generate_instance(config, seed)
            feasible, costs = base.build_costs(tasks, config)
            myopic, _ = base.greedy_arrival(tasks, feasible, costs, config)
            pairs = cqb.extract_conflict_pairs(tasks, feasible, costs, myopic, max_pairs=6, config=config)
            if pairs:
                selected.append((config["name"], seed))
                found += 1
            offset += 1
    return selected


INSTANCES = select_instances()

FAKE_BACKEND_NAMES = ["FakeJakartaV2", "FakeSherbrooke", "FakeKyoto"]
DEPTH_SENSITIVITY_MAX_PAIRS = 2  # keep p=2,3 COBYLA refinement bounded


def cost(qubo: cqb.CompactQUBO, bits: tuple[int, ...]) -> float:
    return cqb.cost(qubo, bits)


def normalization_scale(qubo: cqb.CompactQUBO) -> float:
    terms = [abs(float(v)) for v in qubo.linear] + [abs(v) for v in qubo.quadratic.values()]
    return max(1.0, max(terms) if terms else 1.0)


def add_cost_layer(circuit: QuantumCircuit, qubo: cqb.CompactQUBO, gamma: float, scale: float) -> None:
    for idx, coeff in enumerate(qubo.linear):
        circuit.rz(-gamma * float(coeff) / scale, idx)
    for (i, j), coeff in qubo.quadratic.items():
        c = coeff / scale
        circuit.rz(-gamma * c / 2.0, i)
        circuit.rz(-gamma * c / 2.0, j)
        circuit.rzz(gamma * c / 2.0, i, j)


def build_qaoa_circuit(qubo: cqb.CompactQUBO, gammas: list[float], betas: list[float], measure: bool) -> QuantumCircuit:
    circuit = QuantumCircuit(qubo.qubits, qubo.qubits if measure else 0)
    circuit.h(range(qubo.qubits))
    scale = normalization_scale(qubo)
    for gamma, beta in zip(gammas, betas):
        add_cost_layer(circuit, qubo, gamma, scale)
        for qubit in range(qubo.qubits):
            circuit.rx(2.0 * beta, qubit)
    if measure:
        circuit.measure(range(qubo.qubits), range(qubo.qubits))
    return circuit


def expected_cost_statevector(qubo: cqb.CompactQUBO, gammas: list[float], betas: list[float], costs: dict[tuple[int, ...], float]) -> float:
    circuit = build_qaoa_circuit(qubo, gammas, betas, measure=False)
    state = Statevector.from_instruction(circuit)
    probs = state.probabilities()
    expected = 0.0
    for index, probability in enumerate(probs):
        bits = tuple((index >> qubit) & 1 for qubit in range(qubo.qubits))
        expected += probability * costs[bits]
    return float(expected)


def probability_distribution(qubo: cqb.CompactQUBO, gammas: list[float], betas: list[float]) -> dict[tuple[int, ...], float]:
    circuit = build_qaoa_circuit(qubo, gammas, betas, measure=False)
    state = Statevector.from_instruction(circuit)
    probs = state.probabilities()
    return {tuple((index >> q) & 1 for q in range(qubo.qubits)): float(p) for index, p in enumerate(probs)}


def optimize_qaoa_p1(qubo: cqb.CompactQUBO, costs: dict[tuple[int, ...], float]) -> tuple[float, float, float]:
    best = (0.0, 0.0, float("inf"))
    for gamma in np.linspace(0.0, 2.0 * math.pi, 19):
        for beta in np.linspace(0.0, math.pi / 2.0, 19):
            expected = expected_cost_statevector(qubo, [float(gamma)], [float(beta)], costs)
            if expected < best[2]:
                best = (float(gamma), float(beta), expected)
    return best


def optimize_qaoa_depth(qubo: cqb.CompactQUBO, costs: dict[tuple[int, ...], float], depth: int, seed_gamma: float, seed_beta: float) -> tuple[list[float], list[float], float]:
    if depth == 1:
        gamma, beta, expected = optimize_qaoa_p1(qubo, costs)
        return [gamma], [beta], expected
    from scipy.optimize import minimize

    x0 = np.array([seed_gamma] * depth + [seed_beta] * depth)

    def objective(x: np.ndarray) -> float:
        gammas, betas = list(x[:depth]), list(x[depth:])
        return expected_cost_statevector(qubo, gammas, betas, costs)

    result = minimize(objective, x0, method="COBYLA", options={"maxiter": 200, "rhobeg": 0.3})
    gammas, betas = list(result.x[:depth]), list(result.x[depth:])
    return gammas, betas, float(result.fun)


def random_baseline(qubo: cqb.CompactQUBO, costs: dict[tuple[int, ...], float], optimum_cost: float) -> dict[str, float]:
    n = qubo.qubits
    total_states = 2**n
    degeneracy = sum(1 for c in costs.values() if abs(c - optimum_cost) < 1e-9)
    p_optimum_per_shot = degeneracy / total_states
    expected_value = sum(costs.values()) / total_states  # E[C] under a uniform random sampler
    return {
        "degeneracy": degeneracy,
        "p_optimum_per_shot_uniform": p_optimum_per_shot,
        "p_optimum_at_least_once_2048_shots_uniform": 1.0 - (1.0 - p_optimum_per_shot) ** 2048,
        "expected_cost_uniform": expected_value,
    }


def summarize_distribution(probs: dict[tuple[int, ...], float], costs: dict[tuple[int, ...], float], optimum_cost: float, worst_cost: float) -> dict[str, float]:
    cost_range = max(worst_cost - optimum_cost, 1e-9)
    expected = sum(p * costs[bits] for bits, p in probs.items())
    p_optimum = sum(p for bits, p in probs.items() if abs(costs[bits] - optimum_cost) < 1e-9)
    near = {}
    for pct in (0.01, 0.05, 0.10):
        threshold = optimum_cost + pct * cost_range
        near[pct] = sum(p for bits, p in probs.items() if costs[bits] <= threshold + 1e-12)
    normalized_gap = (expected - optimum_cost) / cost_range
    return {
        "expected_cost": expected,
        "p_optimum_per_shot": p_optimum,
        "p_optimum_at_least_once_2048_shots": 1.0 - (1.0 - p_optimum) ** 2048,
        "near_optimal_1pct": near[0.01],
        "near_optimal_5pct": near[0.05],
        "near_optimal_10pct": near[0.10],
        "normalized_optimality_gap": normalized_gap,
    }


def available_fake_backends():
    import qiskit_ibm_runtime.fake_provider as fp

    backends = []
    for name in FAKE_BACKEND_NAMES:
        cls = getattr(fp, name, None)
        if cls is None:
            continue
        try:
            backends.append((name, cls()))
        except Exception as exc:  # pragma: no cover - depends on installed backend set
            print(f"Skipping {name}: {type(exc).__name__}: {exc}")
    return backends


def backend_qubits(backend) -> int:
    if hasattr(backend, "num_qubits"):
        return int(backend.num_qubits)
    if hasattr(backend, "configuration"):
        return int(backend.configuration().num_qubits)
    return 0


def bits_from_count_key(key: str, qubits: int) -> tuple[int, ...]:
    return tuple(int(ch) for ch in key[::-1].zfill(qubits))


def run_on_backend(name: str, simulator, circuit: QuantumCircuit, costs: dict[tuple[int, ...], float], optimum_cost: float, qubits: int, shots: int = 2048) -> dict[str, Any]:
    transpiled = transpile(circuit, simulator, optimization_level=1)
    result = simulator.run(transpiled, shots=shots).result()
    counts = result.get_counts()
    total = sum(counts.values())
    expected = 0.0
    best_cost = float("inf")
    optimum_shots = 0
    for key, count in counts.items():
        bits = bits_from_count_key(key, qubits)
        c = costs[bits]
        expected += count * c / total
        best_cost = min(best_cost, c)
        if abs(c - optimum_cost) < 1e-9:
            optimum_shots += count
    return {
        "depth": transpiled.depth(), "shots": total, "expected_cost": expected,
        "best_cost": best_cost, "success_probability": optimum_shots / total,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fake_backends = available_fake_backends()

    depth_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []

    for config_name, seed in INSTANCES:
        config = CONFIG_BY_NAME[config_name]
        tasks = base.generate_instance(config, seed)
        feasible, costs_model = base.build_costs(tasks, config)
        myopic, myopic_result = base.greedy_arrival(tasks, feasible, costs_model, config)
        qubo = cqb.build_compact_qubo_from_instance(tasks, feasible, costs_model, myopic, max_pairs=6, name=f"{config_name}_{seed}", config=config)
        if qubo.qubits == 0:
            continue
        qubo_costs = cqb.all_costs(qubo)
        optimum_bits, optimum_cost = min(qubo_costs.items(), key=lambda kv: kv[1])
        _, worst_cost = max(qubo_costs.items(), key=lambda kv: kv[1])

        baseline = random_baseline(qubo, qubo_costs, optimum_cost)

        depths = [1, 2, 3] if len(qubo.pairs) <= DEPTH_SENSITIVITY_MAX_PAIRS else [1]
        seed_gamma = seed_beta = 0.0
        for depth in depths:
            gammas, betas, sv_expected = optimize_qaoa_depth(qubo, qubo_costs, depth, seed_gamma, seed_beta)
            if depth == 1:
                seed_gamma, seed_beta = gammas[0], betas[0]
            probs = probability_distribution(qubo, gammas, betas)
            dist_summary = summarize_distribution(probs, qubo_costs, optimum_cost, worst_cost)

            circuit = build_qaoa_circuit(qubo, gammas, betas, measure=True)
            simulators = [("AerSimulator_ideal", "", AerSimulator())]
            for name, backend in fake_backends:
                simulators.append((name, backend_qubits(backend), AerSimulator.from_backend(backend)))

            for backend_name, backend_n_qubits, simulator in simulators:
                fits = backend_n_qubits == "" or int(backend_n_qubits) >= qubo.qubits
                row = {
                    "instance": qubo.name, "scenario": config_name, "seed": seed, "pairs": len(qubo.pairs),
                    "qubits": qubo.qubits, "depth_p": depth, "backend": backend_name,
                    "backend_qubits": backend_n_qubits, "executed": fits,
                    "optimum_cost": optimum_cost, "worst_cost": worst_cost, "m_conf": qubo.m_conf,
                    "statevector_expected_cost": sv_expected,
                    **{f"exact_{k}": v for k, v in dist_summary.items()},
                    **{f"random_baseline_{k}": v for k, v in baseline.items()},
                }
                if fits:
                    sampled = run_on_backend(backend_name, simulator, circuit, qubo_costs, optimum_cost, qubo.qubits)
                    row.update({f"sampled_{k}": v for k, v in sampled.items()})
                depth_rows.append(row)

        detail_rows.append(
            {
                "instance": qubo.name, "scenario": config_name, "seed": seed, "pairs": len(qubo.pairs),
                "qubits": qubo.qubits, "myopic_cost": myopic_result["total_cost"], "m_conf": qubo.m_conf,
                "pair_low_ids": ";".join(str(p.low_id) for p in qubo.pairs),
                "pair_critical_ids": ";".join(str(p.critical_id) for p in qubo.pairs),
            }
        )
        print(f"{config_name} seed={seed}: {len(qubo.pairs)} real conflict pairs -> {qubo.qubits} qubits")

    write_csv(OUTPUT_DIR / "compact_conflict_depth_details.csv", depth_rows)
    write_csv(OUTPUT_DIR / "compact_conflict_instances.csv", detail_rows)
    metadata = {
        "qiskit_version": qiskit.__version__,
        "qiskit_aer_version": qiskit_aer.__version__,
        "fake_backends": [name for name, _ in fake_backends],
        "instances": INSTANCES,
        "depth_sensitivity_max_pairs": DEPTH_SENSITIVITY_MAX_PAIRS,
        "note": (
            "Compact conflict QUBOs are derived from real, solved (greedy-arrival) scenario "
            "instances -- see compact_conflict_qubo.py -- not synthesized. Backends are IBM "
            "fake-provider noise models (backend-informed simulation), not physical hardware."
        ),
    }
    (OUTPUT_DIR / "compact_conflict_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {len(depth_rows)} depth/backend rows and {len(detail_rows)} instance rows to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
