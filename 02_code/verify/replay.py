"""Replay check: re-run a random sample of recorded jobs with the present code.

The job lists come from the documented commands themselves (the runner is
intercepted, nothing is written), and every recorded field except wall-clock times
must be reproduced under the rules of ``verify.compare``: discrete results exactly, real
numbers within 1e-9.  This detects any change of code, configuration or input data after a
battery was run, and does not take the rounding of another processor for one.  The report
gives the largest deviation found, and whether the values are identical bit by bit.

Two exceptions, both in E10.  Rows whose angles are optimised again are compared by what the
angles achieve, and the recorded values are recomputed at the recorded angles (rules 3 and 4 of
``verify.compare``).  QAOA samples drawn with a noise model: for the same seed the
Qiskit compiler returns one of several equivalent circuits (same couplers, depth and
number of two-qubit gates, other one-qubit gates), and the counts then differ.  In
these rows the structure must be equal and the estimates must agree within five
standard errors of the difference of two samples.

To see the effect of another rounding on the same machine, set NPY_DISABLE_CPU_FEATURES="AVX2 FMA3" and
OPENBLAS_CORETYPE=Nehalem and choose another --out; 05_runs/replay_check_without_avx2.json is such a run.

Usage: python -m verify.replay [--per-battery 5] [--seed 1] [--workers 4] [--only E04 E07] [--out FILE]
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import runpy
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_name] = "1"  # as in the workers of the runner; the noisy simulator divides the shots among its threads, so another number gives another sample

from uavsched import runner  # noqa: E402
from verify.compare import PRINTED, TOLERANCE, compare, deviation  # noqa: E402

COMMANDS = [("batteries.e00_regression", []), ("batteries.e00_qubo", []), ("batteries.e00_physical", []), ("batteries.e01_ablation", []), ("batteries.e01_ablation", ["--draws"]), ("batteries.e02_penalty", []),
            ("batteries.e03_scalability", []), ("batteries.e03_controls", []), ("batteries.e03_equal_time", []), ("batteries.e04_components", []), ("batteries.e04_components", ["--sweep"]), ("batteries.e05_preference", []), ("batteries.e06_scenarios", ["E06"]),
            ("batteries.e06_scenarios", ["E06B"]), ("batteries.e07_flypaw", []), ("batteries.e08_ericsson", []), ("batteries.e09_google", []), ("batteries.e10_qaoa", ["--angles"]), ("batteries.e10_qaoa", [])]
CLOCK = {"runtime_s", "elapsed_s", "milp_s", "milp_runtime_s", "bnb_runtime_s", "lp_runtime_s", "optimiser_s", "run_s", "build_s", "total_s", "time_s", "enumeration_s", "generation_s", "seconds"}  # wall clock only; model times such as c_latency_s are compared


# Estimates of a noisy sample -> largest possible standard deviation of one shot, in units of `span`
ESTIMATES = {"success": 0.5, "surrogate_feasible": 0.5, "normalised_gap": 0.5, "expected_cost": 0.5, "tv_to_uniform": None}


def noisy_sample(row: dict) -> bool:
    return row.get("kind") == "sampled" and row.get("backend") != "ideal"


def far(field: str, a: dict, b: dict, span: float) -> bool:
    """True when two estimates of the same quantity differ by more than five standard errors."""
    if field == "tv_to_uniform":  # sum over all states: at most sqrt(states / shots) / 2 of sampling error in each sample
        return abs(a[field] - b[field]) > 2 * 0.5 * (2 ** a["qubits"] / a["shots"]) ** 0.5
    return abs(a[field] - b[field]) > 5 * ESTIMATES[field] * (span if field == "expected_cost" else 1.0) * (2 / a["shots"]) ** 0.5


class Captured(Exception):
    pass


def capture(module: str, argv: list[str]):
    """Job list and name of the worker that a documented command would execute."""
    box = {}

    def fake(battery, jobs, worker, **kwargs):
        box.update(battery=battery, jobs=jobs, worker=worker.__name__)
        raise Captured

    real, old = runner.run_jobs, sys.argv
    importlib.import_module(module)
    patched = [m for m in list(sys.modules.values()) if getattr(m, "run_jobs", None) is real]
    try:
        for m in patched:
            m.run_jobs = fake
        sys.argv = [module, *argv]
        try:
            runpy.run_module(module, run_name="__main__")
        except Captured:
            pass
    finally:
        for m in patched:
            m.run_jobs = real
        sys.argv = old
    return box["battery"], box["jobs"], box["worker"]


def recorded(battery: str, keys: set[str]) -> dict[str, list[dict]]:
    rows, previous, decode, start = {}, None, json.JSONDecoder().raw_decode, '{"job": '
    with open(runner.RUNS / battery / "rows.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith(start):
                raise ValueError(f"{battery}: unexpected record {line[:60]!r}")
            key = decode(line, len(start))[0]  # keys may contain commas
            if key in keys:
                if key != previous:
                    rows[key] = []  # the last execution of a job is the valid one
                rows[key].append(json.loads(line))
            previous = key
    return rows


def searched(battery: str, row: dict) -> tuple[set[str], dict[str, float]]:
    """Rows with angles optimised again: fields that describe the path of the search, and outcomes with their unit."""
    if battery == "E10_angles":
        pairs = [[0.0, *map(float, p.split(","))] for p in row["hamiltonian"].split("|")]
        return ({"gammas", "betas", "evaluations", "start_values", "converged_starts", "best_converged", "starts_within_1pct"},
                {"expected": sum(max(p) - min(p) for p in pairs)})
    shares = dict.fromkeys(("success", "surrogate_feasible", "normalised_gap", "tv_to_uniform"), 1.0)
    if battery == "E10" and row.get("kind") == "statevector" and row.get("protocol") == "first_submission":
        return {"gammas", "betas"}, {**shares, "expected": 0.0, "expected_cost": 0.0}  # 0: cost range of the instance
    if battery == "E10" and row.get("kind") == "range_check" and row.get("step") == "refined":
        return {"gamma", "beta"}, {**shares, "expected_cost": 0.0}
    return set(), {}


def single_start(battery: str, row: dict) -> bool:
    """Searches of the first submission from one start and with a cap: the end point depends on the rounding (rule 4)."""
    return battery == "E10" and row.get("protocol") == "first_submission" and row.get("r", 1) > 1


def at_recorded_angles(battery: str, job: dict, old: list[dict]) -> float:
    """Largest deviation between the recorded outcomes of a search and those of the circuit at the recorded angles."""
    import numpy as np
    from batteries import e10_qaoa as q
    from uavsched import legacy_bridge as lb

    worst = 0.0
    if battery == "E10_angles":
        table = np.array(job["table"])
        return max(deviation(float((q.pair_probabilities(table, row["scale"], row["gammas"], row["betas"]) * table).sum()), row["expected"]) for row in old)
    qubo = q.compact(job["scenario"], job["seed"])["qubo"]
    table, value, scale = q.pair_table(qubo), q.energies(qubo), lb.legacy("run_qiskit_compact_conflict_battery").normalization_scale(qubo)
    bits = (np.arange(2 ** qubo.qubits)[:, None] >> np.arange(qubo.qubits)) & 1
    valid = np.all(bits[:, 1::2] <= bits[:, 0::2], axis=1)
    for row in old:
        if not searched(battery, row)[0]:
            continue
        gammas, betas = (row["gammas"], row["betas"]) if "gammas" in row else ([row["gamma"]], [row["beta"]])
        now = q.summarise(q.joint(q.pair_probabilities(table, scale, gammas, betas)), value, valid)
        worst = max(worst, *(deviation(now[k], row[k]) for k in now if k in row and k != "best_cost"))
    return worst


def differences(battery: str, old: list[dict], new: list[dict], found: dict) -> list[str]:
    """Fields with another value.  `found` collects fields that only a later version records, and the deviations."""
    if len(old) != len(new):
        return [f"{len(old)} rows recorded, {len(new)} now"]
    out = []
    instance = next((r for r in old if r.get("kind") == "instance"), {})
    span = instance.get("worst", 0.0) - instance.get("optimum", 0.0)
    for i, (a, b) in enumerate(zip(old, new)):
        path, outcome = searched(battery, a)
        for k in sorted((set(a) | set(b)) - {"job"} - CLOCK):
            if k not in a:
                found["added"].add(k)
                continue
            if k in b and k in ESTIMATES and noisy_sample(a) and not far(k, a, b, span):
                continue
            if k in b and k in path:
                found["searched_again"] += a[k] != b[k]
                continue
            if k in b and k in outcome:
                d = abs(a[k] - b[k]) / (outcome[k] or span)
                if not single_start(battery, a):
                    found["largest_deviation_after_search"] = max(found["largest_deviation_after_search"], d)
                equal = d <= PRINTED
                if not equal and single_start(battery, a):
                    found["single_start_ended_elsewhere"].append({"job": a["job"], "r": a["r"], "field": k, "recorded": a[k], "now": b[k], "deviation": d})
                    continue
            else:
                equal, d = compare(a[k], b[k]) if k in b else (False, 0.0)
                if equal:
                    found["largest_deviation"] = max(found["largest_deviation"], d)
                    found["rounded"] += d > 0
            if not equal:
                out.append(f"row {i} field {k}: {str(a.get(k))[:60]} -> {str(b.get(k))[:60]}")
    return out


def repeat(task: tuple[str, str, dict]) -> tuple[list[dict], float]:
    """Run one job in a worker process."""
    module, worker, job = task
    runner.normal_scheduling()
    t0 = time.perf_counter()
    rows = getattr(importlib.import_module(module), worker)(job)
    return [json.loads(json.dumps(runner.jsonable(r), allow_nan=False)) for r in rows], time.perf_counter() - t0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-battery", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--workers", type=int, default=4, help="run times are not compared, so jobs may share the machine")
    parser.add_argument("--out", default=str(runner.RUNS / "replay_check.json"))
    args = parser.parse_args()
    plan, report, bad = [], [], 0
    for module, argv in COMMANDS:
        battery, jobs, worker = capture(module, argv)
        if args.only and battery not in args.only:
            continue
        done = {k for k, s in runner.finished_jobs(runner.RUNS / battery).items() if s == "ok"}
        pool = sorted((j for j in jobs if j["job"] in done), key=lambda j: j["job"])
        chosen = random.Random(f"{args.seed}/{battery}").sample(pool, min(args.per_battery, len(pool)))
        plan.append((module, argv, battery, worker, chosen, len(pool), len(jobs)))
    with ProcessPoolExecutor(args.workers) as executor:
        first = sorted(range(len(plan)), key=lambda i: not plan[i][2].startswith("E10"))  # the longest jobs start first
        futures = {i: [executor.submit(repeat, (plan[i][0], plan[i][3], job)) for job in plan[i][4]] for i in first}
        for i, (module, argv, battery, worker, chosen, recorded_jobs, planned) in enumerate(plan):
            old = recorded(battery, {j["job"] for j in chosen})
            wrong, seconds = {}, 0.0
            found = {"added": set(), "rounded": 0, "largest_deviation": 0.0, "searched_again": 0, "largest_deviation_after_search": 0.0, "single_start_ended_elsewhere": [], "at_recorded_angles": 0.0}
            for job, future in zip(chosen, futures[i]):
                new, spent = future.result()
                seconds += spent
                diff = differences(battery, old[job["job"]], new, found)
                if battery.startswith("E10"):
                    d = at_recorded_angles(battery, job, old[job["job"]])
                    found["at_recorded_angles"] = max(found["at_recorded_angles"], d)
                    if d > TOLERANCE:
                        diff.append(f"the circuit at the recorded angles deviates by {d:.1e} from the record")
                if diff:
                    wrong[job["job"]] = diff[:10]
            bad += len(wrong)
            same = not (wrong or found["rounded"] or found["searched_again"] or found["largest_deviation_after_search"])
            noisy = sum(noisy_sample(r) for v in old.values() for r in v)
            report.append({"battery": battery, "command": " ".join(["python -m", module, *argv]), "recorded_jobs": recorded_jobs, "planned_jobs": planned, "replayed": [j["job"] for j in chosen],
                           "rows": sum(len(r) for r in old.values()), "rows_compared_within_sampling_error": noisy, "different": wrong,
                           "identical_bit_by_bit" + (" (without the noisy samples)" if noisy else ""): same, "values_with_another_rounding": found["rounded"], "largest_deviation": found["largest_deviation"],
                           "search_fields_with_another_value": found["searched_again"], "largest_deviation_after_search": found["largest_deviation_after_search"],
                           **({"largest_deviation_at_recorded_angles": found["at_recorded_angles"], "single_start_searches_that_ended_elsewhere": found["single_start_ended_elsewhere"]} if battery.startswith("E10") else {}),
                           "fields_recorded_only_since_a_later_version": sorted(found["added"]), "seconds": round(seconds, 1)})
            detail = "identical" if same else f"{found['rounded']} values rounded otherwise (at most {found['largest_deviation']:.1e})" + (f", after a new search at most {found['largest_deviation_after_search']:.1e}" if found["searched_again"] else "")
            print(f"{battery:14s} {len(chosen)} of {recorded_jobs} jobs replayed, {report[-1]['rows']} rows, different: {len(wrong)}; {detail}  ({seconds:.1f} s)" + (f"  new fields: {sorted(found['added'])}" if found["added"] else ""), flush=True)
            if battery.startswith("E10"):
                elsewhere = found["single_start_ended_elsewhere"]
                print(f"    recorded values at the recorded angles: largest deviation {found['at_recorded_angles']:.1e}; searches from one start that ended elsewhere: {len({(x['job'], x['r']) for x in elsewhere})}" + (f", deviation up to {max(x['deviation'] for x in elsewhere):.1e}" if elsewhere else ""), flush=True)
            for k, v in wrong.items():
                print("   ", k, v[:4], flush=True)
    if not args.only:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"seed": args.seed, "rules": "verify/compare.py", "tolerance": TOLERANCE, "tolerance_after_search": PRINTED, "disabled_cpu_features": os.environ.get("NPY_DISABLE_CPU_FEATURES", ""), "code": runner.code_hashes(), "batteries": report}, fh, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
