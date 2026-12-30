"""Four-qubit QAOA sanity check.

Derives a 2-conflict-pair (4-qubit) instance from a real, solved scenario
using compact_conflict_qubo.py -- the identical derivation used by the
larger battery (run_qiskit_compact_conflict_battery.py), fixed to exactly
one small, clearly-cited instance for a minimal, easy-to-follow
illustration. Grid search (51x51) and the fake-backend list/shot count
match what the manuscript describes.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import qiskit
import qiskit_aer
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

import compact_conflict_qubo as cqb
import run_article_extended_experiments as base

OUTPUT_DIR = Path("outputs") / "qiskit_conflict_sanity_check"
FIGURES_DIR = OUTPUT_DIR / "figures"

SCENARIO_NAME = "small_medium"
SEED = 60000


def build_instance_qubo() -> cqb.CompactQUBO:
    config = next(c for c in base.CONFIGS if c["name"] == SCENARIO_NAME)
    tasks = base.generate_instance(config, SEED)
    feasible, costs = base.build_costs(tasks, config)
    myopic, _ = base.greedy_arrival(tasks, feasible, costs, config)
    return cqb.build_compact_qubo_from_instance(tasks, feasible, costs, myopic, max_pairs=2, name=f"{SCENARIO_NAME}_{SEED}_sanity", config=config)


def add_cost_layer(circuit: QuantumCircuit, qubo: cqb.CompactQUBO, gamma: float) -> None:
    for idx, coeff in enumerate(qubo.linear):
        circuit.rz(-gamma * float(coeff), idx)
    for (i, j), coeff in qubo.quadratic.items():
        circuit.rz(-gamma * coeff / 2.0, i)
        circuit.rz(-gamma * coeff / 2.0, j)
        circuit.rzz(gamma * coeff / 2.0, i, j)


def build_qaoa_circuit(qubo: cqb.CompactQUBO, gamma: float, beta: float, measure: bool) -> QuantumCircuit:
    circuit = QuantumCircuit(qubo.qubits, qubo.qubits if measure else 0)
    circuit.h(range(qubo.qubits))
    add_cost_layer(circuit, qubo, gamma)
    for qubit in range(qubo.qubits):
        circuit.rx(2.0 * beta, qubit)
    if measure:
        circuit.measure(range(qubo.qubits), range(qubo.qubits))
    return circuit


def expected_cost_statevector(qubo: cqb.CompactQUBO, gamma: float, beta: float, costs: dict[tuple[int, ...], float]) -> float:
    circuit = build_qaoa_circuit(qubo, gamma, beta, measure=False)
    state = Statevector.from_instruction(circuit)
    probabilities = state.probabilities()
    expected = 0.0
    for index, probability in enumerate(probabilities):
        bits = tuple((index >> qubit) & 1 for qubit in range(qubo.qubits))
        expected += probability * costs[bits]
    return float(expected)


def grid_search_qaoa(qubo: cqb.CompactQUBO, costs: dict[tuple[int, ...], float]) -> tuple[float, float, float]:
    best = (0.0, 0.0, float("inf"))
    for gamma in np.linspace(0.0, math.pi, 51):
        for beta in np.linspace(0.0, math.pi / 2.0, 51):
            expected = expected_cost_statevector(qubo, float(gamma), float(beta), costs)
            if expected < best[2]:
                best = (float(gamma), float(beta), expected)
    return best


def bits_from_count_key(key: str, qubits: int) -> tuple[int, ...]:
    return tuple(int(ch) for ch in key[::-1].zfill(qubits))


def summarize_counts(counts: dict[str, int], qubo: cqb.CompactQUBO, costs: dict[tuple[int, ...], float], optimum_cost: float) -> dict:
    shots = sum(counts.values())
    expected = 0.0
    best_bits, best_cost = None, float("inf")
    optimum_shots = 0
    for key, count in counts.items():
        bits = bits_from_count_key(key, qubo.qubits)
        c = costs[bits]
        expected += count * c / shots
        if c < best_cost:
            best_cost, best_bits = c, bits
        if abs(c - optimum_cost) < 1e-9:
            optimum_shots += count
    return {
        "shots": shots, "expected_cost": expected, "best_cost": best_cost,
        "best_bits": "".join(str(b) for b in best_bits), "success_probability": optimum_shots / shots,
    }


def available_fake_backends():
    import qiskit_ibm_runtime.fake_provider as fp

    names = ["FakeLimaV2", "FakeQuitoV2", "FakeJakartaV2", "FakeSherbrooke", "FakeKyoto"]
    backends = []
    for name in names:
        cls = getattr(fp, name, None)
        if cls is None:
            continue
        try:
            backends.append((name, cls()))
        except Exception as exc:  # pragma: no cover
            print(f"Skipping {name}: {type(exc).__name__}: {exc}")
    return backends


def backend_qubits(backend) -> int:
    if hasattr(backend, "num_qubits"):
        return int(backend.num_qubits)
    if hasattr(backend, "configuration"):
        return int(backend.configuration().num_qubits)
    return 0


def run_backend(name: str, simulator, circuit: QuantumCircuit, shots: int = 4096) -> dict:
    transpiled = transpile(circuit, simulator, optimization_level=1)
    result = simulator.run(transpiled, shots=shots).result()
    return {"backend": name, "depth": transpiled.depth(), "counts": result.get_counts()}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    qubo = build_instance_qubo()
    costs = cqb.all_costs(qubo)
    optimum_bits, optimum_cost = min(costs.items(), key=lambda kv: kv[1])
    greedy_bits = tuple([0] * qubo.qubits)  # "do nothing" = keep the myopic assignment
    greedy_cost = costs[greedy_bits]

    gamma, beta, expected = grid_search_qaoa(qubo, costs)
    measured_circuit = build_qaoa_circuit(qubo, gamma, beta, measure=True)

    rows = []
    details = {
        "qiskit_version": qiskit.__version__, "qiskit_aer_version": qiskit_aer.__version__,
        "source_scenario": SCENARIO_NAME, "source_seed": SEED,
        "gamma": gamma, "beta": beta, "statevector_expected_cost": expected,
        "optimum_bits": "".join(str(b) for b in optimum_bits), "optimum_cost": optimum_cost,
        "greedy_bits": "".join(str(b) for b in greedy_bits), "greedy_cost": greedy_cost,
        "bit_labels": qubo.bit_labels, "linear": qubo.linear.tolist(),
        "quadratic": {f"{i},{j}": v for (i, j), v in qubo.quadratic.items()}, "m_conf": qubo.m_conf,
        "note": "QUBO derived from a real solved instance (compact_conflict_qubo.py), not a hand-typed literal.",
    }

    ideal_run = run_backend("AerSimulator_ideal", AerSimulator(), measured_circuit)
    rows.append({"backend": "AerSimulator_ideal", "backend_qubits": "", "depth": ideal_run["depth"], **summarize_counts(ideal_run["counts"], qubo, costs, optimum_cost)})

    for name, fake_backend in available_fake_backends():
        qubits = backend_qubits(fake_backend)
        if qubits < qubo.qubits:
            continue
        try:
            simulator = AerSimulator.from_backend(fake_backend)
            backend_run = run_backend(name, simulator, measured_circuit)
            rows.append({"backend": name, "backend_qubits": qubits, "depth": backend_run["depth"], **summarize_counts(backend_run["counts"], qubo, costs, optimum_cost)})
        except Exception as exc:
            rows.append({"backend": name, "backend_qubits": qubits, "depth": "", "shots": "", "expected_cost": "", "best_cost": "", "best_bits": "", "success_probability": "", "error": f"{type(exc).__name__}: {exc}"})

    with (OUTPUT_DIR / "conflict_sanity_check_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT_DIR / "conflict_sanity_check_metadata.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(f"Saved corrected 4-qubit sanity check outputs in {OUTPUT_DIR.resolve()}")
    print(f"qubits={qubo.qubits}, optimum_cost={optimum_cost}, source={SCENARIO_NAME} seed={SEED}")


if __name__ == "__main__":
    main()
