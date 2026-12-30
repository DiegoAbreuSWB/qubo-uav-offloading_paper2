"""Shared parts of the physical batteries (E02_physical, E04, E06, E06B, E07, E09).

Every battery solves each instance with the seven comparators of the paper, with SA
for the run time of QFA, and with the MILP.  The start temperature and the penalty
scale are the same for both annealers and are fixed beforehand on calibration seeds
that are never used in the evaluation.

The biased proposal of QFA is drawn by rejection (``kernel.REJECTION``): same law as the
published listing of all fitting options, whose cost grows with the options of a task.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Callable

import numpy as np

from uavsched import kernel
from uavsched import physical as ph
from uavsched import solvers as sv
from uavsched import workloads as wl
from uavsched.instance import BASE_PENALTY, evaluate
from uavsched.runner import CONFIGS, load_config, load_rows, normal_scheduling, run_jobs

CALIBRATION_OFFSET = 700_000


def work_pressure(system, tasks, windows_s=(2.0, 4.0)) -> dict[str, float]:
    """Released work divided by the work all edge servers can do: independent of how supply is split among servers."""
    supply = sum(e.speed * e.units for e in system.edges)
    release = np.array([t.release for t in tasks]) * system.dt
    cycles = np.array([t.cycles for t in tasks])
    out = {"work_avg": float(cycles.sum() / (supply * system.dt * system.slots))}
    for w in windows_s:
        out[f"work_peak_{w:g}s"] = float(max(cycles[(release >= r) & (release < r + w)].sum() for r in release) / (supply * w))
    return out


def los_parts(cfg: dict, condition: dict, seed: int):
    """System, tasks and link of a scenario with external trajectories and a modelled line-of-sight link.

    The same seed gives the same trajectories, tasks and link in every condition of a
    battery; only the factor declared by the condition changes.
    """
    system = {**cfg["system"], **condition.get("system", {})}
    system["weights"] = {**cfg["system"]["weights"], **condition.get("weights", {})}
    dt, base_dt = system["dt_s"], cfg["system"]["dt_s"]
    spec, t = {**cfg["tasks"], **condition.get("tasks", {})}, {**cfg["trajectory"], **condition.get("trajectory", {})}
    position, speed = wl.waypoint_hover(seed, spec["uavs"], system["slots"], dt, t["area_m"], t["altitude_m"], tuple(t["speed_mps"]), tuple(t["hover_s"]))
    rate = wl.los_rate(position, np.array(cfg["access_points_m"], dtype=float), wl.Radio(**cfg["radio"]))
    original = wl.make_tasks(seed, spec, base_dt, cfg["nominal"])
    tasks = wl.change_slot(original, base_dt, dt)
    built = wl.system_from(system)
    hidden = sum(t.release for t in tasks) * dt - sum(t.release for t in original) * base_dt  # waiting before a rounded release is not in the cost
    return built, tasks, rate, {"hidden_wait_s": hidden, "flight_j": float(wl.propulsion_power(speed).sum() * dt), "mean_rate_mbps": float(rate.mean() / 1e6), "min_rate_mbps": float(rate.min() / 1e6), **work_pressure(built, tasks)}


def los_instance(cfg: dict, condition: dict, seed: int):
    system, tasks, rate, extra = los_parts(cfg, condition, seed)
    return ph.build(condition["name"], system, tasks, rate), extra


def solver_of(cfg: dict, condition: dict) -> dict[str, Any]:
    """Budget of a condition: the solver block of the battery, with the overrides of the condition."""
    return {**cfg["solver"], **condition.get("solver", {})}


def greedy_reference(inst, scale: float) -> dict[str, Any]:
    return min((evaluate(inst, sv.run_greedy(inst, r), BASE_PENALTY * scale) for r in sv.GREEDY), key=lambda e: e["energy"])


def exact_optimum(inst, time_limit: float) -> dict[str, Any]:
    """MILP without the columns that no schedule at least as cheap as the best greedy one can use (exact reduction)."""
    costs = [e["cost"] for e in (evaluate(inst, sv.run_greedy(inst, r)) for r in sv.GREEDY) if e["feasible"]]
    return sv.exact_milp(inst, time_limit, upper=min(costs) if costs else None)


def settings(battery: str, condition: str) -> dict[str, float]:
    """Temperature, penalty scale and time ratio fixed on calibration seeds before the evaluation."""
    chosen = json.loads((CONFIGS / f"{battery}.calibration.json").read_text(encoding="utf-8"))
    ratio = json.loads((CONFIGS / f"{battery}.time_ratio.json").read_text(encoding="utf-8"))["ratio"]
    return {"t_start": chosen["t_start"], "penalty_scale": chosen["penalty_scale"], "same_time_ratio": ratio[condition]}


def solve(inst, base: dict[str, Any], seed: int, solver: dict[str, Any], tuned: dict[str, float]) -> list[dict]:
    scale = tuned["penalty_scale"]
    base = {**base, "seed": seed, "tasks": inst.n_tasks, "options": inst.n_options, "digest": wl.digest(inst), **tuned,
            **{f"pressure_{k}": v for k, v in ph.pressure(inst, tuple(solver["pressure_windows"])).items()}}
    exact = exact_optimum(inst, solver["milp_time_limit_s"])
    base.update(milp_status=exact["status"], milp_cost=exact["cost"], milp_bound=exact["bound"], milp_gap=exact["mip_gap"], milp_s=exact["runtime_s"], milp_nodes=exact["nodes"])
    rows = []
    if exact["assignment"] is not None:
        rows.append({**base, "method": "MILP", "runtime_s": exact["runtime_s"], **evaluate(inst, exact["assignment"], BASE_PENALTY * scale), "assignment": exact["assignment"]})
    for name, row in sv.solve_all(inst, seed, solver["proposals_per_task"] * inst.n_tasks, solver["restarts"], scale,
                                  t_start=tuned["t_start"], full_eval=False, same_time_ratio=tuned["same_time_ratio"], draws=kernel.REJECTION).items():
        rows.append({**base, "method": name, **row})
    return rows


def calibration_rows(inst, condition: str, seed: int, grid: list[list[float]], solver) -> list[dict]:
    """Both annealers for every (temperature, penalty scale) of the grid, on a calibration seed."""
    rows = []
    for t_start, scale in grid:
        start = greedy_reference(inst, scale)
        out = sv.solve_all(inst, seed, solver["proposals_per_task"] * inst.n_tasks, solver["restarts"], scale, methods=("SA", "QFA"), t_start=t_start, full_eval=False, draws=kernel.REJECTION)
        rows += [{"condition": condition, "seed": seed, "t_start": t_start, "penalty_scale": scale, "method": m, "feasible": r["feasible"], "cost": r["cost"], "overflow_total": r["overflow_total"],
                  "start_cost": start["cost"], "start_feasible": start["feasible"], "unchanged": bool(abs(r["energy"] - start["energy"]) < 1e-6)} for m, r in out.items()]
    return rows


def calibrate(battery: str, conditions: list[dict], make: Callable[[dict, int], tuple[Any, dict]], worker, workers: int) -> None:
    """Fix the start temperature, then the penalty scale, on seeds that the evaluation never uses.

    1. temperature: at a fixed high scale, the value with the lowest mean cost relative to the start, over both
       annealers and all conditions; an infeasible output counts as the start itself (ratio one);
    2. penalty scale at that temperature: the smallest one with feasible outputs of both annealers everywhere.
       An instance without any feasible output is left out only if the MILP proves that it has no feasible schedule.
    """
    cfg = load_config(battery)
    rule = cfg["calibration"]
    folder = f"{battery}_calibration"

    def stage(name: str, seeds: int, grid: list[list[float]]):
        jobs = [{"job": f"{name}/{c['name']}/{k}", "condition": c, "seed": CALIBRATION_OFFSET + k, "calibration": grid} for c in conditions for k in range(seeds)]
        run_jobs(folder, jobs, worker, workers=workers, config=cfg)
        rows = load_rows(folder)
        return rows[rows.job.str.startswith(name + "/")]

    first = stage("temperature", rule["temperature_seeds"], [[t, rule["temperature_scale"]] for t in rule["temperatures"]])
    first = first.assign(ratio=np.where(first.feasible, first.cost / first.start_cost, 1.0))
    by_t = first.groupby("t_start").agg(ratio=("ratio", "mean"), feasible=("feasible", "mean"), unchanged=("unchanged", "mean"))
    by_method = first.groupby(["t_start", "method"]).ratio.mean().unstack()
    t_start = float(by_t.ratio.idxmin())
    second = stage(f"scale@{t_start:g}", rule["scale_seeds"], [[t_start, s] for s in rule["scales"]])
    solved = second.groupby(["condition", "seed"]).feasible.any()
    by_name = {c["name"]: c for c in conditions}
    impossible = [(c, int(k)) for c, k in solved.index[~solved] if exact_optimum(make(by_name[c], int(k))[0], cfg["solver"]["milp_time_limit_s"])["status"] == "infeasible"]
    second = second[[(c, int(k)) not in impossible for c, k in zip(second.condition, second.seed)]]
    share = second.groupby(["penalty_scale", "method"]).feasible.mean().unstack()
    good = [s for s in rule["scales"] if share.loc[s].min() == 1.0]
    table = f"{by_t.join(by_method).round(4).to_string()}\n{share.round(4).to_string()}"
    if not good:
        raise SystemExit(f"[{battery}] no scale of the grid satisfies the rule at T={t_start:g}; extend the grid in the configuration\n{table}")
    result = {"battery": battery, "t_start": t_start, "t_end": sv.cooling(t_start)[1], "penalty_scale": good[0], "rule": rule,
              "mean_cost_relative_to_start": {f"{t:g}": {**{m: float(by_method.loc[t, m]) for m in by_method}, "both": float(by_t.ratio[t]), "feasible_share": float(by_t.feasible[t]), "start_returned_share": float(by_t.unchanged[t])} for t in by_t.index},
              "feasible_share_by_scale": {f"{s:g}": {m: float(v) for m, v in share.loc[s].items()} for s in share.index},
              **({"no_feasible_schedule": [{"condition": c, "seed": k} for c, k in impossible]} if impossible else {})}
    (CONFIGS / f"{battery}.calibration.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"[{battery}] T_start {t_start:g}, penalty scale {good[0]}\n{table}")


def measure_ratio(battery: str, conditions: list[dict], make: Callable[[dict, int], tuple[Any, dict]], instances: int = 3, repeats: int = 3) -> None:
    """Run time of QFA divided by that of SA for the same number of proposals, per condition.

    Same settings as the evaluation, incremental scoring, no counters, one process, runs of
    the methods interleaved, nothing else active.  ``ratio`` is for the draw by rejection that
    the batteries use; ``ratio_scan`` is for the published listing of all fitting options."""
    normal_scheduling()
    cfg = load_config(battery)
    tuned = json.loads((CONFIGS / f"{battery}.calibration.json").read_text(encoding="utf-8"))
    hot, cold = sv.cooling(tuned["t_start"])
    arms = {"SA": ("SA", kernel.SCAN), "QFA": ("QFA", kernel.REJECTION), "QFA_scan": ("QFA", kernel.SCAN)}
    ratio, listed, detail = {}, {}, {}
    for c in conditions:
        solver, values = solver_of(cfg, c), []
        for k in range(instances):
            inst, _ = make(c, CALIBRATION_OFFSET + k)
            pen = BASE_PENALTY * tuned["penalty_scale"]
            init = min((sv.run_greedy(inst, r) for r in sv.GREEDY), key=lambda a: evaluate(inst, a, pen)["energy"])
            spent, full = {name: [] for name in arms}, solver["proposals_per_task"] * inst.n_tasks
            steps = full * solver["restarts"]
            for r in range(repeats + 1):
                for name, (policy, draws) in arms.items():
                    part = 5 if name == "QFA_scan" else 1  # slow and only for information: a fifth of the proposals
                    t0 = time.perf_counter()
                    sv.run_anneal(inst, init, pen, 1 + r, full // part, solver["restarts"], policy, full_eval=False, instrument=False, t_start=hot, t_end=cold, draws=draws)
                    spent[name].append((time.perf_counter() - t0) * full / (full // part))
            t = {name: float(np.median(v[1:])) for name, v in spent.items()}  # the first call may include compilation
            values.append({"seed": CALIBRATION_OFFSET + k, "options_per_task": inst.n_options / inst.n_tasks, **{f"{name.lower()}_ns_per_proposal": 1e9 * v / steps for name, v in t.items()}, "ratio": t["QFA"] / t["SA"], "ratio_scan": t["QFA_scan"] / t["SA"]})
        ratio[c["name"]], listed[c["name"]] = (round(float(np.median([v[k] for v in values])), 2) for k in ("ratio", "ratio_scan"))
        detail[c["name"]] = values
        print(battery, c["name"], ratio[c["name"]], [round(v["ratio"], 2) for v in values], "| listing all options:", listed[c["name"]], flush=True)
    (CONFIGS / f"{battery}.time_ratio.json").write_text(json.dumps({"battery": battery, "ratio": ratio, "ratio_scan": listed, "measured": detail, "how": measure_ratio.__doc__.split("\n\n")[1].strip()}, indent=1), encoding="utf-8")


def main(battery: str, conditions: list[dict], make, worker, extra_jobs: Callable[[dict], list[dict]] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--calibrate", action="store_true", help="fix the temperature and the penalty scale on the calibration seeds and stop")
    parser.add_argument("--ratio", action="store_true", help="measure the time ratio of the annealers and stop")
    parser.add_argument("--budget", type=float, default=None)
    args = parser.parse_args()
    if args.calibrate:
        calibrate(battery, conditions, make, worker, args.workers)
        return
    if args.ratio:
        measure_ratio(battery, conditions, make)
        return
    cfg = load_config(battery)
    jobs = [{"job": f"{c['name']}/{k}", "condition": c, "seed": cfg["seed_base"] + k} for c in conditions for k in range(c.get("seeds", cfg["seeds"]))]
    run_jobs(battery, jobs, worker, workers=args.workers, config=cfg, budget_s=args.budget)
