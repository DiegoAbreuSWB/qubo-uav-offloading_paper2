"""Minimal, deterministic Qiskit circuit smoke test. Not a QAOA
battery: fixed, small angles and shot count, one instance, one backend,
just enough to catch "the circuit-building/execution path is broken" (a
signature error, a Qiskit API change, an off-by-one in qubit count) fast
enough for the regular suite.
"""

from __future__ import annotations

from qiskit_aer import AerSimulator

import compact_conflict_qubo as cqb
import run_article_extended_experiments as base
import run_qiskit_compact_conflict_battery as battery


def _tiny_two_qubit_qubo() -> cqb.CompactQUBO:
    """small_medium seed=60001 has exactly 1 real conflict pair (2 qubits);
    reused here as a fixed, real (not synthetic) small instance."""
    config = next(c for c in base.CONFIGS if c["name"] == "small_medium")
    seed = 60001
    tasks = base.generate_instance(config, seed)
    feasible, costs = base.build_costs(tasks, config)
    myopic, _ = base.greedy_arrival(tasks, feasible, costs, config)
    qubo = cqb.build_compact_qubo_from_instance(tasks, feasible, costs, myopic, max_pairs=1, name="smoke", config=config)
    assert qubo.qubits == 2, f"expected the fixed smoke-test instance to yield 2 qubits, got {qubo.qubits}"
    return qubo


def test_qaoa_circuit_builds_and_runs_on_ideal_aer_without_exception():
    qubo = _tiny_two_qubit_qubo()
    circuit = battery.build_qaoa_circuit(qubo, gammas=[0.7], betas=[0.4], measure=True)
    assert circuit.num_qubits == qubo.qubits == 2

    simulator = AerSimulator(seed_simulator=12345)
    shots = 128
    result = simulator.run(circuit, shots=shots).result()
    counts = result.get_counts()

    assert sum(counts.values()) == shots, "shot count in the returned counts must match the requested shots"
    assert len(counts) > 0
    for bitstring in counts:
        assert len(bitstring) == qubo.qubits, f"bitstring {bitstring!r} does not have the expected {qubo.qubits} bits"
        assert set(bitstring) <= {"0", "1"}


def test_qaoa_circuit_is_deterministic_given_a_fixed_simulator_seed():
    qubo = _tiny_two_qubit_qubo()
    circuit = battery.build_qaoa_circuit(qubo, gammas=[0.7], betas=[0.4], measure=True)

    counts_a = AerSimulator(seed_simulator=777).run(circuit, shots=64).result().get_counts()
    counts_b = AerSimulator(seed_simulator=777).run(circuit, shots=64).result().get_counts()
    assert counts_a == counts_b, "same circuit + same simulator seed must reproduce identical shot counts"
