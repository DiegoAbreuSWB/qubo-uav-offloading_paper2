"""Small end-to-end reproduction: generation and import, solvers, validation, export, analysis and figure.

It runs in about one minute and covers every kind of input of the paper: a published
synthetic scenario, the physical model, the measured link, the cluster trace and one
compact QAOA circuit.  Results are compared with ``reference_small.json`` under the rules of
``verify/compare.py``: schedules exactly, costs within rounding.  The QAOA part has two checks.
Circuits at the angles stored by the battery must give the recorded probabilities within
rounding.  Angles that are optimised again end at slightly different values on another
processor, so there the probability must agree to the precision printed in the paper.
It checks the executable path; it does not replace the full batteries.

Usage (from this folder): python reproduce_small.py [--out DIR] [--write-reference]
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

from batteries import e00_physical, e07_flypaw, e09_google, e10_qaoa, phys
from uavsched import kernel, oracle
from uavsched import legacy_bridge as lb
from uavsched import physical as ph
from uavsched import solvers as sv
from uavsched import workloads as wl
from uavsched.instance import RES_NAMES
from uavsched.runner import load_config, load_rows
from uavsched.stats import compare
from verify.compare import PRINTED, TOLERANCE, deviation

REFERENCE = HERE / "reference_small.json"
SEEDS, PROPOSALS_PER_TASK = 5, 100  # a tenth of the budget of the full physical batteries


def named(battery: str, name: str) -> dict:
    return next(c for c in load_config(battery)["conditions"] if c["name"] == name)


def cases():
    """(source, condition, seed, instance, re-evaluation by an independent program, solver settings)."""
    config = lb.find_config("medium_high")
    legacy = lb.legacy("run_article_extended_experiments")
    for k in range(SEEDS):
        seed = config["seed_start"] + k
        inst = lb.make(config, seed)
        parts = lb.legacy("additional_experiments").build_instance(config, seed)

        def published(assignment, inst=inst, parts=parts):
            tasks, feasible, costs = parts
            chosen = {t.id: feasible[t.id][o - inst.opt_ptr[t.id]] for t, o in zip(tasks, assignment)}
            r = legacy.evaluate_assignment("check", chosen, tasks, costs, config)
            return r["total_cost"], r["edge_overflow"] + r["local_overflow"]

        yield "synthetic", config["name"], seed, inst, published, {"iterations": config["iterations"], "restarts": config["restarts"], "penalty_scale": float(config.get("capacity_penalty_scale", 1.0))}
    physical = {"E04": ("physical model", "uplink2-adv"), "E07": ("measured link", "2022-01-13_w1-n30-measured"), "E09": ("cluster trace", "w8-n40-stratified")}
    for battery, (source, name) in physical.items():
        cfg, tuned = load_config(battery), phys.settings(battery, name)
        for k in range(SEEDS):
            seed = cfg["seed_base"] + k
            system, tasks, rate = e00_physical.parts(battery, named(battery, name), seed)
            inst = ph.build(name, system, tasks, rate)

            def simulated(assignment, inst=inst, system=system, tasks=tasks, rate=rate):
                cost, excess = oracle.check(system, [oracle.simulate(system, t, rate, *e00_physical.key_of(inst, system, o)) for t, o in zip(tasks, assignment)])
                return cost, sum(excess[n] for n in RES_NAMES)

            yield source, name, seed, inst, simulated, {"iterations": PROPOSALS_PER_TASK * inst.n_tasks, "restarts": cfg["solver"]["restarts"], "penalty_scale": tuned["penalty_scale"], "t_start": tuned["t_start"], "full_eval": False, "draws": kernel.REJECTION}


def solve(out: Path) -> pd.DataFrame:
    rows, schedules = [], []
    for source, condition, seed, inst, check, solver in cases():
        exact = (sv.exact_milp if source == "synthetic" else phys.exact_optimum)(inst, 60.0)  # as in the batteries
        results = {"MILP": {"cost": exact["cost"], "feasible": True, "overflow_total": 0, "assignment": exact["assignment"], "runtime_s": exact["runtime_s"]},
                   **sv.solve_all(inst, seed, **solver)}
        for method, r in results.items():
            cost, excess = check(r["assignment"])
            rows.append({"source": source, "condition": condition, "seed": seed, "digest": wl.digest(inst), "tasks": inst.n_tasks, "options": inst.n_options, "method": method, "cost": r["cost"], "feasible": bool(r["feasible"]),
                         "excess": int(r["overflow_total"]), "optimum": exact["cost"], "optimum_status": exact["status"], "checked_cost": cost, "checked_excess": int(excess), "runtime_s": r["runtime_s"]})
            schedules += [{"source": source, "seed": seed, "method": method, "task": i, "resource": int(inst.kind[o]), "destination": int(inst.dest[o]), "start_slot": int(inst.slot[o]), "completion_slot": int(inst.completion[o]), "deadline_slot": int(inst.deadline[i])}
                          for i, o in enumerate(r["assignment"])]
    table = pd.DataFrame(rows)
    table.to_csv(out / "results.csv", index=False)
    pd.DataFrame(schedules).to_csv(out / "schedules.csv", index=False)
    return table


def circuit() -> dict:
    """One six-qubit instance, r=1: optimised angles, exact state, ideal sampling and the uniform baseline."""
    e10_qaoa.CFG["full_range"]["starts"] = 5
    found = e10_qaoa.compact("medium_high", lb.find_config("medium_high")["seed_start"])
    qubo = found["qubo"]
    battery = lb.legacy("run_qiskit_compact_conflict_battery")
    table, value, scale = e10_qaoa.pair_table(qubo), e10_qaoa.energies(qubo), battery.normalization_scale(qubo)
    chosen = e10_qaoa.optimise(e10_qaoa.canonical(table), scale, 1)
    p = e10_qaoa.joint(e10_qaoa.pair_probabilities(table, scale, chosen["gammas"], chosen["betas"]))
    sampled, _ = e10_qaoa.sample("ideal", battery.build_qaoa_circuit(qubo, chosen["gammas"], chosen["betas"], measure=True), qubo.qubits, 11)
    best = np.abs(value - value.min()) < 1e-9
    return {"qubits": qubo.qubits, "success": float(p[best].sum()), "sampled_success": float(sampled[best].sum()), "uniform_success": float(best.mean())}


def stored_circuits() -> dict:
    """The same instance at the angles stored by the battery, r=1, 2, 3: closed form and Qiskit state vector against the record."""
    from qiskit.quantum_info import Statevector

    seed = lb.find_config("medium_high")["seed_start"]
    qubo = e10_qaoa.compact("medium_high", seed)["qubo"]
    battery = lb.legacy("run_qiskit_compact_conflict_battery")
    table, value, scale = e10_qaoa.pair_table(qubo), e10_qaoa.energies(qubo), battery.normalization_scale(qubo)
    best = np.abs(value - value.min()) < 1e-9
    r = load_rows("E10")
    r = r[(r.instance == f"medium_high_{seed}") & (r.kind == "statevector") & (r.protocol == "full_range")]
    out, largest = {}, 0.0
    for row in r.sort_values("r").to_dict("records"):
        closed = e10_qaoa.joint(e10_qaoa.pair_probabilities(table, scale, row["gammas"], row["betas"]))
        qiskit = Statevector.from_instruction(battery.build_qaoa_circuit(qubo, row["gammas"], row["betas"], measure=False)).probabilities()
        largest = max(largest, *(deviation(float(p[best].sum()), row["success"]) for p in (closed, qiskit)), *(deviation(float(p @ value), row["expected_cost"]) for p in (closed, qiskit)))
        out[f"r={int(row['r'])}"] = float(closed[best].sum())
    return {"success": out, "largest_deviation": largest}


def figure(table: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"Arrival": ("#c0392b", "*"), "Priority": ("#7f8c8d", "s"), "SA": ("#1f5fa8", "x"), "QFA": ("#111111", "o")}
    gap = table.assign(gap=100 * (table.cost - table.optimum) / table.optimum)[table.feasible]
    mean = gap.groupby(["source", "method"], sort=False).gap.mean().unstack()
    fig, ax = plt.subplots(figsize=(6.2, 2.8), layout="constrained")
    for k, (method, (color, marker)) in enumerate(style.items()):
        ax.plot(mean[method], np.arange(len(mean)) + 0.12 * (k - 1.5), marker, color=color, label=method, markersize=7, linestyle="none")
    ax.set_yticks(np.arange(len(mean)), mean.index)
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(-0.05, 1000)
    ax.set_xlabel(f"Mean gap to the certified optimum (%), {SEEDS} instances per input")
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax.legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"gap.{suffix}", dpi=150)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE.parent / "05_runs" / "small_reproduction")
    parser.add_argument("--write-reference", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    table = solve(args.out)
    paired = compare(table, [("QFA", "Arrival"), ("QFA", "SA")], by=["source", "condition"])
    paired.to_csv(args.out / "paired.csv", index=False)
    figure(table, args.out)
    quantum = circuit()

    error = float(((table.cost - table.checked_cost).abs() / table.checked_cost.abs().clip(lower=1)).max())
    certified = table[(table.optimum_status == "optimal") & table.feasible]
    checks = {"every optimum certified": bool((table.optimum_status == "optimal").all()),
              "costs equal in the independent evaluation (relative error < 1e-9)": error < 1e-9,
              "capacity excess equal in the independent evaluation": bool((table.excess == table.checked_excess).all()),
              "no feasible schedule below the optimum": bool((certified.cost >= certified.optimum * (1 - 1e-9)).all())}
    values = {f"{r.source}/{r.seed}/{r.method}": [r.digest, r.cost, r.feasible] for r in table.itertuples()}
    if args.write_reference:
        REFERENCE.write_text(json.dumps({"values": values, "circuit": quantum}, indent=0), encoding="utf-8")
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    different = [k for k, v in reference["values"].items() if k not in values or values[k][0] != v[0] or values[k][2] != v[2] or not math.isclose(values[k][1], v[1], rel_tol=TOLERANCE)]
    checks[f"{len(reference['values'])} schedules equal to the reference"] = not different and len(values) == len(reference["values"])
    stored, change = stored_circuits(), abs(quantum["success"] - reference["circuit"]["success"])
    checks[f"QAOA circuits at the stored angles equal to the record (r=1, 2, 3; tolerance {TOLERANCE:g})"] = len(stored["success"]) == 3 and stored["largest_deviation"] <= TOLERANCE
    checks[f"QAOA success after a new angle search equal to the reference to the printed precision ({100 * PRINTED:g} percentage points)"] = change <= PRINTED
    packages = ["numpy", "scipy", "numba", "pandas", "matplotlib", "qiskit", "qiskit-aer", "qiskit-ibm-runtime"]
    report = {"checks": checks, "different": different, "max_relative_cost_error": error, "circuit": quantum, "circuits_at_stored_angles": stored, "change_of_success_after_new_search": change, "seconds": round(time.time() - t0, 1),
              "python": sys.version.split()[0], "virtual_environment": sys.prefix != sys.base_prefix, "platform": platform.platform(), "packages": {p: version(p) for p in packages}}
    (args.out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(table.groupby(["source", "method"], sort=False).cost.mean().unstack().round(1).to_string())
    print(paired[["source", "method", "reference", "n", "mean_diff", "ci_low", "ci_high", "p_holm"]].round(4).to_string(index=False))
    print("QAOA:", {k: round(v, 4) for k, v in quantum.items()})
    print(f"QAOA at the stored angles: {', '.join(f'{k} {v:.4f}' for k, v in stored['success'].items())}, largest deviation {stored['largest_deviation']:.1e}; after a new search the success changes by {100 * change:.4f} percentage points")
    for name, ok in checks.items():
        print("PASS" if ok else "FAIL", name)
    print(f"{len(table)} schedules, {report['seconds']} s, output in {args.out}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
