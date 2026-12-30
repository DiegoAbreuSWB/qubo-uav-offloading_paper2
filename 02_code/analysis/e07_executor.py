"""How much do the executed plans of E07 depend on the rule that handles a late link?

In the battery, a task that can no longer finish at its destination runs onboard from its planned start, as if the
controller recognised it at once, and an upload holds the channel through an outage.  Here the controller knows only
the past: an upload starts as planned or when the channel becomes free, is abandoned after ``patience`` seconds without
progress, and the task then waits for the onboard processor.  The time, energy and channel lost are paid.
No solver runs: the stored plans of the battery are carried out again, slot by slot.

Usage: python -m analysis.e07_executor
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from batteries import e07_flypaw as e07
from uavsched import physical as ph
from uavsched.instance import CLOUD, EDGE, LOCAL
from uavsched.runner import ROOT, load_rows


def simulate(plan, assignment, system, tasks, rate: np.ndarray, patience_s: float) -> dict[str, float]:
    """Slot-by-slot execution of ``assignment`` (options of ``plan``) on the link ``rate`` (bit/s per slot)."""
    dt, patience = system.dt, patience_s / system.dt
    kind, start = plan.kind[assignment], plan.slot[assignment]
    order = sorted(range(len(tasks)), key=lambda i: (start[i], plan.release[i], i))
    uploads = [i for i in order if kind[i] != LOCAL]
    ready_local = [(int(start[i]), i) for i in order if kind[i] == LOCAL]
    ready_edge: list[tuple[int, int]] = []
    slots = {(LOCAL, i): ph.slots_for(t.cycles / system.local.speed, dt) for i, t in enumerate(tasks)}
    slots |= {(EDGE, i): ph.slots_for(t.cycles / system.edges[0].speed, dt) for i, t in enumerate(tasks)}
    slots |= {(CLOUD, i): ph.slots_for(t.cycles / system.cloud_speed + t.bits / system.backhaul_bps + system.backhaul_delay, dt) for i, t in enumerate(tasks)}
    busy = {LOCAL: [], EDGE: []}  # end slots of the running tasks
    units = {LOCAL: system.local.units, EDGE: system.edges[0].units}
    done, held, live = {}, np.zeros(len(tasks)), np.zeros(len(tasks))
    ran_onboard = {i for i in order if kind[i] == LOCAL}
    current, bits, idle, t, abandoned = None, 0.0, 0, 0, 0
    while len(done) < len(tasks):
        for place, queue in ((LOCAL, ready_local), (EDGE, ready_edge)):
            busy[place] = [e for e in busy[place] if e > t]
            queue.sort(key=lambda x: x[0])  # first come, first served; equal times keep the planned order
            while queue and queue[0][0] <= t and len(busy[place]) < units[place]:
                i = queue.pop(0)[1]
                done[i] = t + slots[place, i]
                busy[place].append(done[i])
        if current is None and uploads and start[uploads[0]] <= t:
            current, bits, idle = uploads.pop(0), 0.0, 0
        if current is not None:
            i, gain = current, (rate[t] * dt if t < len(rate) else 0.0)
            need = tasks[i].bits
            held[i] += dt
            if gain > 0 and bits + gain >= need * (1 - ph.EPS):
                live[i] += dt * min(1.0, (need - bits) / gain)
                current = None
                if kind[i] == CLOUD:
                    done[i] = t + 1 + slots[CLOUD, i]
                else:
                    ready_edge.append((t + 1, i))
            else:
                bits, idle = bits + gain, (0 if gain > 0 else idle + 1)
                live[i] += dt if gain > 0 else 0.0
                if idle >= patience or t >= len(rate) - 1:  # nothing is known about the link after the window
                    current, abandoned = None, abandoned + 1
                    ran_onboard.add(i)
                    ready_local.append((t + 1, i))
        t += 1
    w, ref, cost, on_time, late_sum = system.weights, system.refs, 0.0, [], 0.0
    for i, task in enumerate(tasks):
        late = max(0, done[i] - task.deadline) * dt
        energy = system.tx_power * live[i] + (system.local.joules(task.cycles) if i in ran_onboard else 0.0)
        cost += ph.COST_SCALE * (w["latency"] * (done[i] - task.release) * dt / ref["latency_s"] + w["energy"] * energy / ref["energy_j"]
                                 + w["comm"] * held[i] / ref["comm_s"] + w["late"] * task.priority * late / ref["late_s"])
        on_time.append(late == 0)
        late_sum += task.priority * late
    critical = np.array([task.critical for task in tasks])
    return {"cost": cost, "abandoned": abandoned, "deadline_critical": float(np.mean(np.array(on_time)[critical])), "weighted_late_s": late_sum, "last_slot": max(done.values())}


def main() -> None:
    spec = e07.CFG["executor_sensitivity"]
    rows = load_rows("E07")
    plans = rows[(rows.link == "constant_mean") & rows.method.isin(spec["methods"]) & rows.feasible.astype(bool)]
    base = rows[rows.information == "mean rate only"].set_index(["condition", "seed", "method"])
    conditions = {c["name"]: c for c in e07.CFG["conditions"]}
    out = []
    for (name, seed), cell in plans.groupby(["condition", "seed"], sort=False):
        system, tasks, constant = e07.parts(conditions[name], int(seed))
        plan = ph.build(name, system, tasks, constant)
        _, _, measured = e07.parts(conditions[name], int(seed), "measured")
        for r in cell.itertuples():
            x = base.loc[(name.replace("constant_mean", "executed"), seed, r.method)]
            for patience in spec["patience_s"]:
                s = simulate(plan, np.asarray(r.assignment, dtype=int), system, tasks, measured[0, 0], math.inf if patience is None else patience)
                out.append({"condition": x.name[0], "window": r.window, "load": r.load, "seed": seed, "method": r.method, "patience_s": patience, "reference_cost": x.cost, "optimum": x.milp_cost if x.milp_status == "optimal" else np.nan, **s})
    d = pd.DataFrame(out)
    d["change_pct"] = 100 * (d.cost / d.reference_cost - 1)
    g = d.groupby(["window", "load", "method", "patience_s"], sort=False, dropna=False)
    table = g.agg(instances=("cost", "size"), mean_cost=("cost", "mean"), reference_mean_cost=("reference_cost", "mean"), abandoned=("abandoned", "mean"), critical_on_time_pct=("deadline_critical", lambda v: 100 * v.mean())).reset_index()
    table["change_of_mean_pct"] = 100 * (table.mean_cost / table.reference_mean_cost - 1)
    certified = d[d.optimum.notna()]
    table = table.merge(certified.assign(gap=100 * (certified.cost / certified.optimum - 1), ref_gap=100 * (certified.reference_cost / certified.optimum - 1)).groupby(["window", "load", "method", "patience_s"], sort=False, dropna=False).agg(gap_pct=("gap", "mean"), reference_gap_pct=("ref_gap", "mean")).reset_index(), how="left")
    table.to_csv(ROOT / "06_analysis" / "E07_executor_sensitivity.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
