# Quantum-Inspired QUBO Approach for Temporal Computation Offloading in UAV Edge Networks

Code, data, and tests backing the paper *"Quantum-Inspired QUBO Approach for Temporal Computation
Offloading in UAV Edge Networks"* (Diego Medeiros de Abreu, Fabricio Souza Luiz, Antônio Jorge
Gomes Abelém, Marcos César de Oliveira, José Erinaldo da Fonseca, Daniel Haro, Erico Souza
Teixeira, Anderson Santos).

The paper formulates temporal computation offloading in UAV edge networks — deciding whether each
task runs locally, at an edge server, or in the cloud, and in which time slot, under task
priority, deadlines, and local/edge capacity shared across a task's full multi-slot occupied
interval — as a quadratic unconstrained binary optimization (QUBO) problem. It evaluates a
capacity-aware feasibility-biased QUBO annealing heuristic against classical baselines (greedy,
EDF, priority-aware, local search, simulated annealing) and independent exact solvers
(branch-and-bound, SciPy/HiGHS MILP), and derives a compact QAOA encoding of representative
offloading conflicts, evaluated under ideal and noisy (Qiskit fake-backend) simulation.

> These are the unchanged programs of the **first version** of the paper. Current experiments: see the `README.md` at the root. To run the programs or tests of this folder, copy
> the archived results next to them first and work from this folder:
>
> ```
> cp -r ../../01_audit/historical_results/data ../../01_audit/historical_results/outputs .
> ```

## Repository layout

```
*.py         Experiment, analysis, and manuscript-table/figure generation scripts
tests/       Unit, regression, model, QUBO, QAOA, and solver-comparison tests
data/        CSV outputs consumed by the manuscript's tables and figures
```

The scripts expect `data/` and `outputs/` next to them, so work from this folder.

## Setup

Requires Python 3.12. Dependencies are pinned in `requirements.txt`:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

`numpy`/`scipy` alone are enough for every script except the `run_qiskit_*.py` /
`compact_conflict_qubo.py` QAOA path, which additionally needs the `qiskit*` packages already
listed in `requirements.txt`. No API token or cloud account is required: the QAOA experiments run
entirely against Qiskit Aer and Qiskit's local fake-backend simulators, never real quantum
hardware.

## Reproducing the results

Run every command below from this folder (`02_code/legacy`).

```powershell
python run_all_experiments.py                 # main battery (skips the two slow stages)
python run_all_experiments.py --include-slow   # also runs the scalability sweep (~40 min, N up to 1000) and the QAOA fake-backend batteries
python run_unit_tests.py                       # tests/ suite (no pytest dependency)
```

Two tests in `tests/regression/test_manuscript_table_generation.py` read
`outputs/fake_backend_noise/noisy_backend_summary.csv`, which is among the archived results copied above.

`run_all_experiments.py` runs each stage as a plain subprocess, in dependency order, logging
timing and a manifest (experiment id, git commit, timestamp, config, seed, software versions):

1. `run_article_extended_experiments.py` — main 7-scenario battery (must run first; later stages read its output CSV)
2. `additional_experiments.py` — statistics, exact/MILP validation, overload/cloud-relief, figures
3. `heterogeneous_duration_experiments.py`
4. `non_adversarial_experiments.py`
5. `run_noisy_fake_backend_experiments.py` — classical parametric noise stress test (no `qiskit` import)
6. `scalability_experiments.py` *(`--include-slow` only)*
7. `run_qiskit_compact_conflict_battery.py` *(`--include-slow` only)*
8. `run_qiskit_conflict_sanity_check.py` *(`--include-slow` only)*

`generate_manuscript_tables.py` and `qubo_builder.py`/`compact_conflict_qubo.py` provide the
manuscript table formatting and the core QUBO/compact-QAOA construction used by the stages above.
`penalty_resensitivity_sweep.py` is a standalone script, not part of the orchestrated pipeline: it
regenerates `data/penalty_resensitivity_sweep_round2.csv`, the sensitivity sweep behind the
`capacity_penalty_scale=8.0` value used by the Overload scenarios.

## Citation

If you use this code, please cite the paper (full citation to be added once published/preprinted).
