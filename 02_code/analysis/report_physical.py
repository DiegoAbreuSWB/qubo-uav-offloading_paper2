"""LaTeX tables of the physical batteries, built from <battery>_summary.csv and <battery>_paired.csv.

Usage: python -m analysis.report_physical E04 E06 E06B E07 E08 E09   (after analysis.physical)
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from analysis.tex import num, panels, pval, table
from uavsched.runner import ROOT, load_config, load_rows
from uavsched.workloads import make_tasks

A = ROOT / "06_analysis"
GAPS = ["Arrival", "BestGreedy", "SA", "SA_time", "QFA"]
GAP_HEAD = r"Arrival & Best gr. & SA & SA$_t$ & QFA"
WINDOWS = {"2022-01-13/w1": "January", "2022-03-11/w1": "March, first", "2022-03-11/w2": "March, second"}
LOADS = (30, 50, 70)
FLIGHTS = {"yaw315": "September", "yaw45": "October"}  # flown on 2023-09-15 and 2023-10-26


TESTS = {"E04": "a", "E07": "b", "E08": "d", "E06": "c", "E06B": "c", "E09": "c"}  # appendix table with the paired comparisons of each battery


class Battery:
    def __init__(self, name: str):
        self.name, self.cfg = name, load_config(name)
        self.d = pd.read_csv(A / f"{name}_summary.csv").set_index(["condition", "method"])
        self.p = pd.read_csv(A / f"{name}_paired.csv").set_index(["condition", "method", "reference"])
        self.first = load_rows(name).drop_duplicates(["condition", "seed"]).groupby("condition")
        self.instances = self.first.size()
        self.unsolvable = self.first.milp_status.apply(lambda v: int((v == "infeasible").sum()))  # proved by the MILP
        self.marks: set[str] = set()

    def get(self, c, m, k):
        return self.d[k].get((c, m), np.nan)

    def gaps(self, c) -> list[str]:
        """Mean gaps; SA entries carry the result of their paired test against QFA."""
        out = []
        for m in GAPS:
            marks = [] if self.all_feasible(c, m) else [r"\dagger"]
            if m in ("SA", "SA_time"):
                r = self.p.loc[(c, "QFA", m)]
                if r.p_holm < 0.05:
                    marks.append("+" if r.rank_biserial < 0 else "-")
                    if not r.mean_agrees:
                        marks.append(r"\ddagger")
            self.marks.update(marks)
            out.append(num(self.get(c, m, "gap_pct"), 1) + (f"$^{{{''.join(marks)}}}$" if marks else ""))
        return out

    def all_feasible(self, c, m) -> bool:
        """True when the method returns a feasible schedule in every instance that has one."""
        return round(self.get(c, m, "feasible_pct") * self.instances[c] / 100) == self.instances[c] - self.unsolvable[c]

    def executed_gap(self, c, m) -> str:
        mark = "" if self.all_feasible(c, m) else r"$^{\dagger}$"
        self.marks.update([r"\dagger"] if mark else [])
        return num(self.get(c, m, "gap_pct"), 1) + mark

    def note(self, family: str) -> str:
        """Caption sentence that explains the marks used since the last call."""
        text = ""
        if self.marks & {"+", "-"}:
            words = [f"$^{s}$: cost significantly {w} than that of QFA" for s, w in (("+", "higher"), ("-", "lower")) if s in self.marks]
            text = " " + "; ".join(words) + f" (paired Wilcoxon test, Holm-corrected over {family}, $p<0.05$; Table~\\ref{{tab:physical-tests-{TESTS[self.name]}}})."
        else:
            text = f" No difference between SA or SA$_t$ and QFA is significant (paired Wilcoxon test, Holm-corrected over {family})."
        if r"\dagger" in self.marks:
            text += r" $^{\dagger}$: some schedules of the method are infeasible and are excluded from its mean."
        if r"\ddagger" in self.marks:
            text += r" $^{\ddagger}$: the mean difference and the rank test point in opposite directions."
        self.marks = set()
        return text

    def mix(self, c, m="MILP") -> str:
        n = [self.get(c, m, f"n_{k}") for k in ("local", "edge", "cloud")]
        return "/".join(f"{100 * v / sum(n):.0f}" for v in n)

    def on_time(self, c, methods=("Arrival", "QFA", "MILP"), k="deadline_critical") -> str:
        return "/".join(f"{100 * self.get(c, m, k):.0f}" for m in methods)

    def per_task(self, c, k, m="MILP") -> float:
        n = sum(self.get(c, m, f"n_{j}") for j in ("local", "edge", "cloud"))
        return self.get(c, m, k) / n

    def free_optimum(self) -> dict[str, pd.Series]:
        """Mean optimal cost without the limit of one resource; executed plans have no such value."""
        out = {}
        for k in ("uplink", "edge"):
            solved = self.first[f"status_free_{k}"].agg(lambda v: (v == "optimal").sum())
            asked = self.first[f"status_free_{k}"].count()
            assert asked.isin([0]).eq(asked.index.str.endswith(("window_mean", "other_flight"))).all() and (solved[asked > 0] == self.instances[asked > 0]).all(), k
            out[k] = self.first[f"optimum_free_{k}"].mean()[asked > 0]
        return out

    def certified(self, c) -> str:
        return f"{int(self.d.certified.get((c, 'QFA')))}/{self.instances[c]}"

    def certified_note(self, conditions=None) -> str:
        """Sentence of the caption about the certified optima, written from the solver status."""
        conditions = list(self.instances.index) if conditions is None else conditions
        done, total = sum(int(self.d.certified[(c, "QFA")]) for c in conditions), int(self.instances[conditions].sum())
        none = int(self.unsolvable[conditions].sum())
        if done + none == total:
            return "all optima certified" if not none else f"optimum certified in {done}; the other {none} have no feasible schedule, as proved by the MILP"
        return f"{done} of {total} optima certified; gaps use these only"


SA_T = r"SA$_t$ is SA with approximately the run time of QFA."


def work_of(cfg: dict, name: str, seed: int) -> list[float]:
    condition = next(c for c in cfg["conditions"] if c["name"] == name)
    return [t.cycles for t in make_tasks(seed, {**cfg["tasks"], **condition["tasks"]}, cfg["system"]["dt_s"], cfg["nominal"])]


# ----------------------------------------------------------------------------- one table per battery

def e04() -> None:
    demo()
    b = Battery("E04")
    rows = load_rows("E04")
    free = rows[rows.method == "MILP_ignoring_uplink"].groupby("condition").agg(feasible=("feasible", "mean"), excess=("overflow_uplink", "mean"))
    body = []
    bandwidth = [f"uplink{u}-{o}" for u in (24, 4, 2, 1) for o in ("adv", "unc")]
    for units in (24, 4, 2, 1):
        for order, label in (("adv", "Critical last"), ("unc", "Independent")):
            c = f"uplink{units}-{order}"
            body.append(" & ".join([str(units) if order == "adv" else "", label, num(b.first["pressure_peak8_uplink"].mean()[c], 2), num(100 * (1 - free.feasible[c]), 0), b.mix(c),
                                    num(100 * b.get(c, "MILP", "util_uplink"), 0), *b.gaps(c), b.on_time(c)]) + r" \\")
    table("tab_uplink",
          f"Physical battery with a shared uplink (24 tasks, 50 instances per row, {b.certified_note(bandwidth)}). Peak pressure: largest demand for uplink shares in any 2-s window when every task uses its cheapest edge option, divided by the capacity. "
          f"Violated if ignored: instances in which the optimal schedule computed without the uplink limit exceeds it. {SA_T}" + b.note("the eight rows"),
          "tab:uplink", "rlrrrrrrrrrr",
          [r"& & Peak & Violated if & Destinations (\%) & Uplink & \multicolumn{5}{c}{Gap to optimum (\%)} & Critical on time (\%) \\",
           r"\cmidrule(lr){7-11}",
           rf"Shares & Releases & pressure & ignored (\%) & local/edge/cloud & use (\%) & {GAP_HEAD} & Arr./QFA/opt. \\"], body, sep=3)
    body = []
    names = [("", "Equal weights"), ("latency_x3", r"Latency, waiting $\times3$"), ("energy_x3", r"Energy $\times3$"), ("comm_x3", r"Communication $\times3$"), ("no_latency", "No latency or waiting"), ("no_energy", "No energy"), ("no_comm", "No communication")]
    for units in (24, 2):
        for key, label in names:
            c = f"uplink{units}-{key}" if key else f"uplink{units}-adv"
            assert b.per_task(c, "c_weighted_late_s") == 0, c  # stated in the caption
            assert b.all_feasible(c, "BestGreedy") and b.all_feasible(c, "QFA"), c
            body.append(" & ".join([str(units) if not key else "", label, *(num(b.per_task(c, k), 2) for k in ("c_latency_s", "c_wait_s", "c_uav_j")), num(1000 * b.per_task(c, "c_comm_s"), 0),
                                    b.mix(c), num(b.get(c, "BestGreedy", "gap_pct"), 1), num(b.get(c, "QFA", "gap_pct"), 1)]) + r" \\")
    table("tab_components",
          "Effect of the cost weights on the optimal schedule: component means per task and destinations (50 instances per row, " + b.certified_note([f"uplink{u}-{k or 'adv'}" for u in (24, 2) for k, _ in names]) + "). The lateness term stays active in every row, and no task is late in any of the optimal schedules. The optima of the two rows without latency and waiting are not unique, so their waiting times and their shares of edge and cloud are examples (see text).",
          "tab:components", "rlrrrrrrr",
          [r"& & Latency & Waiting & UAV energy & Comm. & Destinations (\%) & \multicolumn{2}{c}{Gap to optimum (\%)} \\", r"\cmidrule(lr){8-9}",
           r"Shares & Objective & (s) & (s) & (J) & (ms) & local/edge/cloud & Best gr. & QFA \\"], body)
    slot_length(b)
    print("excess when ignored", free.excess.round(1).to_dict(), "flight kJ", (b.first.flight_j.mean().iloc[0] / 1000).round(1), "uav J per instance", b.get("uplink2-adv", "MILP", "c_uav_j"))


def demo() -> None:
    """Three simultaneous tasks: a schedule that the server can process and the uplink cannot carry."""
    rows = load_rows("E00_physical")
    d = rows[rows.battery == "demo"].sort_values(["uplink_units", "schedule"])
    assert d.optimum_agrees.all()
    body, seen = [], None
    for r in d.itertuples():
        same = d[(d.uplink_units == r.uplink_units)].cost.nunique() == 1
        if same and r.schedule == "optimum":
            continue
        name = "All uploads at once" + (" (optimal)" if same else "") if r.schedule == "all_offloaded_at_once" else "Optimal"
        body.append(" & ".join(["" if seen == r.uplink_units else f"{r.uplink_units:.0f}", name, "/".join(x["destination"] for x in r.decisions), "/".join(f"{x['completion_s']:.2f}" for x in r.decisions),
                                num(r.cost, 2), f"{r.overflow_edge:.0f}", f"{r.overflow_uplink:.0f}", "yes" if r.feasible else "no"]) + r" \\")
        seen = r.uplink_units
    table("tab_demo",
          "Three tasks released together by three UAVs (1 MB and 2 Gcycles each, due after 1.75 s; the third is critical), with a server that can process all of them in parallel. Excess: units above the capacity, summed over slots. The optima were confirmed by complete enumeration.",
          "tab:uplink-demo", "rlllrrrl",
          [r"Uplink & & Destination of & Completion & & \multicolumn{2}{c}{Capacity excess} & \\", r"\cmidrule(lr){6-7}", r"shares & Schedule & tasks 1/2/3 & (s) & Cost & Server & Uplink & Feasible \\"], body)


def slot_length(b: Battery) -> None:
    """Same instances on three slot lengths.  Releases round up on the coarse grid; the waiting this hides is added back."""
    names = {0.5: "uplink2-dt0.5", 0.25: "uplink2-adv", 0.125: "uplink2-dt0.125"}
    r = load_rows("E04")
    r = r[r.condition.isin(names.values()) & (r.method == "MILP") & (r.milp_status == "optimal")].copy()
    r["corrected"] = r.cost + 100 * b.cfg["system"]["weights"]["wait"] * r.hidden_wait_s / b.cfg["system"]["refs"]["latency_s"]
    t = r.pivot(index="seed", columns="condition", values="corrected").dropna()
    for dt, c in names.items():
        print(f"slot {dt} s: {len(t)} common instances, optimum {100 * (t[c].mean() / t[names[0.25]].mean() - 1):+.1f}% against 0.25 s, rounding {100 * b.get(c, 'MILP', 'c_rounding_s') / b.get(c, 'MILP', 'c_latency_s'):.1f}% of latency, "
              f"gaps {b.gaps(c)}, destinations {b.mix(c)}, on time {b.on_time(c)}")


def rounding(b: Battery) -> None:
    share = {c: 100 * b.get(c, "MILP", "c_rounding_s") / b.get(c, "MILP", "c_latency_s") for c in b.instances.index}
    print(f"{b.name}: rounding to whole slots is {min(share.values()):.1f}-{max(share.values()):.1f}% of the latency of the optimal schedules")


def e06() -> None:
    b, body = Battery("E06"), []
    for c in b.instances.index:
        n, motion, order = c.split("-")
        body.append(" & ".join([n[1:], motion.capitalize(), "Critical last" if order == "adv" else "Independent", num(b.first["pressure_peak8_uplink"].mean()[c], 2), b.mix(c), *b.gaps(c),
                                b.on_time(c), num(b.per_task(c, "c_latency_s"), 2), num(b.per_task(c, "c_uav_j"), 1)]) + r" \\")
    flight = (b.first.flight_j.mean() / 1000).round(0).to_dict()
    table("tab_large_tasks",
          f"Large tasks and three access points (50 instances per row, {b.certified_note()}). Peak pressure as in Table~\\ref{{tab:uplink}}. Latency and UAV energy are means per task of the optimal schedule. {SA_T}" + b.note("the six rows"),
          "tab:large-tasks", "rllrrrrrrrrrr",
          [r"& & & Peak & Destinations (\%) & \multicolumn{5}{c}{Gap to optimum (\%)} & Critical on time (\%) & Latency & Energy \\",
           r"\cmidrule(lr){6-10}", rf"Tasks & UAVs & Releases & pressure & local/edge/cloud & {GAP_HEAD} & Arr./QFA/opt. & (s) & (J) \\"], body, sep=3)
    print("flight energy of the fleet, kJ", flight)


def e06b() -> None:
    b, body = Battery("E06B"), []
    tasks = {"homtasks": "250", "hettasks": "25--475"}
    spread = {t: np.mean([np.std(x, ddof=1) / np.mean(x) for x in (work_of(b.cfg, f"{t}-homservers", b.cfg["seed_base"] + k) for k in range(b.cfg["seeds"]))]) for t in tasks}
    servers = {"homservers": r"$4\times5$ GHz", "hetservers": "3, 4, 6, 7 GHz", "halfsupply": r"$2\times5$ GHz"}
    on_time = min(b.get(c, m, "deadline_critical") for c in b.instances.index for m in GAPS + ["MILP"])
    assert on_time >= 0.997, on_time  # stated in the caption
    for t in tasks:
        for s in servers:
            c = f"{t}-{s}"
            body.append(" & ".join([tasks[t] if s == "homservers" else "", servers[s], num(b.first["work_peak_4s"].mean()[c], 2), b.mix(c), *b.gaps(c),
                                    num(b.per_task(c, "c_latency_s"), 2), num(b.per_task(c, "c_uav_j"), 2), num(b.per_task(c, "c_edge_j"), 2)]) + r" \\")
    table("tab_heterogeneity",
          f"Heterogeneity of tasks and servers (48 tasks, 50 instances per row, {b.certified_note()}). Input sizes vary in every row; with a fixed and a varied number of cycles per bit the coefficient of variation of the work per task is {spread['homtasks']:.2f} and {spread['hettasks']:.2f}. The first two server sets offer the same total speed; the third halves it. Latency and energy are means per task of the optimal schedule; server energy is recorded and is not in the objective. At least 99.7\\% of the critical tasks are on time with every method in every row. Work pressure is the largest demand for edge cycles released in any 4-s window divided by the supply in that window. {SA_T}" + b.note("the six rows"),
          "tab:heterogeneity", "llrrrrrrrrrr",
          [r"Cycles & & Work & Destinations (\%) & \multicolumn{5}{c}{Gap to optimum (\%)} & Latency & \multicolumn{2}{c}{Energy (J)} \\",
           r"\cmidrule(lr){5-9}\cmidrule(lr){11-12}", rf"per bit & Servers & pressure & local/edge/cloud & {GAP_HEAD} & (s) & UAV & Server \\"], body, sep=4)


def e07() -> None:
    b, body, second = Battery("E07"), [], []
    key = lambda w, n, k: f"{w.replace('/', '_')}-n{n}-{k}"  # noqa: E731
    for w, label in WINDOWS.items():
        for n in LOADS:
            c, k, x = (key(w, n, j) for j in ("measured", "constant_mean", "executed"))
            head = [label if n == LOADS[0] else "", str(n)]
            body.append(" & ".join([*head, b.mix(c), *b.gaps(c), b.on_time(c)]) + r" \\")
            second.append(" & ".join([*head, b.mix(k), b.executed_gap(x, "MILP"), b.executed_gap(x, "QFA"), num(b.get(x, "QFA", "moved_onboard"), 1), b.on_time(x, ("QFA", "MILP"))]) + r" \\")
    known, constant = ([key(w, n, k) for w in WINDOWS for n in LOADS] for k in ("measured", "constant_mean"))
    main_note = b.note("the nine rows")
    x = b.d[b.d.index.get_level_values(0).str.endswith("executed")]
    x = x[x.index.get_level_values("method").isin(["QFA", "MILP"])]
    plans, certified, usable = int(x.instances.sum()), int(x.xs("MILP", level="method").plans_certified.sum()), int((x.instances * x.planned_feasible_pct / 100).round().sum())
    plan_note = "" if certified == plans / 2 and usable == plans else f" Of the {plans // 2} optimal plans, {certified} are certified, and {usable} of the {plans} executed plans were feasible as planned."
    panels("tab_flypaw",
           f"Replay of the measured uplink, by flight window and number of tasks (50 task sets per row; {b.certified_note(known)}). Goodput is held between tests (Section~\\ref{{sec:datasets}}). In (a) every method knows the measured link over the whole window. In (b) the destinations are chosen when the link is replaced by its mean rate, and the plans are then executed on the measured link; the gap refers to the optimum with full knowledge. Moved: tasks per instance that the QFA plan offloads and that ran onboard because no slot was left for them from the planned one on.{plan_note} {SA_T}" + main_note,
           "tab:flypaw",
           [("(a) Measured link known", "lrrrrrrrr",
             [r"& & Destinations (\%) & \multicolumn{5}{c}{Gap to optimum (\%)} & Critical on time (\%) \\", r"\cmidrule(lr){4-8}", rf"Window & $N$ & local/edge/cloud & {GAP_HEAD} & Arr./QFA/opt. \\"], body, True),
            ("(b) Only the mean rate known, plans executed on the measured link", "lrrrrrr",
             [r"& & Planned dest. (\%) & \multicolumn{2}{c}{Gap to optimum (\%)} & & Critical on time (\%) \\", r"\cmidrule(lr){4-5}", r"Window & $N$ & local/edge/cloud & Optimal plan & QFA plan & Moved & QFA/optimal plan \\"], second, False)], sep=3)
    body = []
    for w, label in WINDOWS.items():
        for n in LOADS:
            k = key(w, n, "constant_mean")
            body.append(" & ".join([label if n == LOADS[0] else "", str(n), b.mix(k), *b.gaps(k), b.on_time(k), num(b.per_task(k, "c_weighted_late_s"), 2)]) + r" \\")
    table("tab_flypaw_constant", f"Control of the measured-link battery: the link is constant at the mean rate of each window (50 task sets per row; {b.certified_note(constant)}). {SA_T}" + b.note("the nine rows"), "tab:flypaw-constant", "lrrrrrrrrr",
          [r"& & Destinations (\%) & \multicolumn{5}{c}{Gap to optimum (\%)} & Critical on time (\%) & Weighted \\", r"\cmidrule(lr){4-8}",
           rf"Window & $N$ & local/edge/cloud & {GAP_HEAD} & Arrival/QFA/optimum & late (s) \\"], body)
    x = b.d[b.d.index.get_level_values(0).str.endswith("executed")]
    print("executed plans: certified plans", x.plans_certified.min(), "of 50; planned feasible %", x.planned_feasible_pct.unstack().round(0).to_string(), "\nfeasible after execution %", x.feasible_pct.min())


def e08() -> None:
    """Derived uplink of the Ericsson flights: one regime per scarce resource, value of the link, controls."""
    b, known, parts, plans = Battery("E08"), [], [], []
    regimes, short = {"data": "Uplink", "work": "Edge"}, {"yaw315": "Sept.", "yaw45": "Oct."}
    freed = {k: (100 * (1 - v / b.first["milp_cost"].mean())) for k, v in b.free_optimum().items()}
    main = [f"{f}-{r}-n{n}" for r in regimes for n in (25, 40) for f in FLIGHTS]
    head = lambda c, r, n, f: [regimes[r] if (n == 25 and f == "yaw315") else "", str(n) if f == "yaw315" else "", short[f]]  # noqa: E731
    for c in main:
        f, r, n = c.split("-")[0], c.split("-")[1], int(c.split("-n")[1])
        known.append(" & ".join([*head(c, r, n, f), b.mix(c), *b.gaps(c), b.on_time(c), b.on_time(c, k="deadline_noncritical"), num(freed["uplink"][c], 1), num(freed["edge"][c], 1)]) + r" \\")
        parts.append(" & ".join([*head(c, r, n, f), *(num(b.per_task(c, k), 2) for k in ("c_wait_s", "c_upload_s", "c_process_s", "c_backhaul_s", "c_weighted_late_s", "c_uav_j")), num(100 * b.get(c, "MILP", "util_uplink"), 0), num(100 * b.get(c, "MILP", "util_edge"), 0), num(100 * b.get(c, "MILP", "util_local"), 0)]) + r" \\")
    note, certified = b.note("the eight rows"), b.certified_note(main)
    carried = [f"{f}-data-n{n}" for n in (25, 40) for f in FLIGHTS]
    for kind, label in (("window_mean", "Mean rate"), ("other_flight", "Other flight")):
        for c in carried:
            f, n, x = c.split("-")[0], c.split("-n")[1], f"{c}-{kind}"
            plans.append(" & ".join([label if c == carried[0] else "", n if f == "yaw315" else "", short[f], b.mix(x), b.executed_gap(x, "MILP"), b.executed_gap(x, "QFA"), num(b.get(x, "QFA", "moved_onboard"), 1), b.on_time(x, ("QFA", "MILP"))]) + r" \\")
    dagger = r" $^{\dagger}$: some executed schedules are infeasible and are excluded from the mean." if r"\dagger" in b.marks and r"\dagger" not in note else ""
    b.marks = set()
    head3 = r"Scarce & & &"
    panels("tab_ericsson",
           f"Uplink derived from the received 5G power of two flights, one regime per scarce resource (50 task sets per row; {certified}). In (a) every method knows the link. Without limit: reduction of the optimal cost when any number of uploads, or of tasks at the edge server, may run at the same time. In (b) the components are means per task of the optimal schedule; processing includes, for cloud tasks, the backhaul transfer, which is also shown separately, and its delay; use is the occupied share of the capacity over the horizon. In (c) the destinations are chosen for the mean rate of the window or for the link of the other flight at the same elapsed time, and the plans are executed on the link of the flight; the gap refers to the optimum with full knowledge. Destinations in (c) are those of the optimal plan after execution. Moved: tasks per instance that found no room at the destination of the QFA plan from the planned slot on and were placed by the later rules of Section~\\ref{{sec:information}} (11 tasks in all rows together, 7 of them onboard). On time: arrival order/QFA/optimum in (a). {SA_T}" + note + dagger,
           "tab:ericsson",
           [("(a) Link known", "lrlrrrrrrrrrr",
             [r"Scarce & & & Destinations (\%) & \multicolumn{5}{c}{Gap to optimum (\%)} & \multicolumn{2}{c}{On time (\%)} & \multicolumn{2}{c}{Without limit (\%)} \\", r"\cmidrule(lr){5-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}",
              rf"resource & $N$ & Flight & local/edge/cloud & {GAP_HEAD} & Critical & Ordinary & Uplink & Edge \\"], known, True),
            ("(b) Components of the optimal schedule", "lrlrrrrrrrrr",
             [head3 + r" Waiting & Upload & Processing & Backhaul & Weighted & UAV energy & \multicolumn{3}{c}{Use (\%)} \\", r"\cmidrule(lr){10-12}",
              r"resource & $N$ & Flight & (s) & (s) & (s) & (s) & late (s) & (J) & Uplink & Edge & Onboard \\"], parts, True),
            ("(c) Another link assumed, plans executed on the link of the flight (communication scarce)", "lrlrrrrr",
             [r"Assumed & & & Destinations (\%) & \multicolumn{2}{c}{Gap to optimum (\%)} & & Critical on time (\%) \\", r"\cmidrule(lr){5-6}", r"link & $N$ & Flight & local/edge/cloud & Optimal plan & QFA plan & Moved & QFA/optimal plan \\"], plans, True)], sep=3)
    body = []
    controls = [(f"{f}-data-n{n}-downlink", "Downlink as uplink", n, f) for n in (25, 40) for f in FLIGHTS] + [(f"{f}-data-n25-x{x}", f"Derived uplink $\\times{x}$", 25, f) for x in ("0.5", "2") for f in FLIGHTS]
    seen = set()
    for c, label, n, f in controls:
        body.append(" & ".join(["" if label in seen else label, str(n) if f == "yaw315" else "", short[f], num(b.first["mean_rate_mbps"].mean()[c], 1), b.mix(c), *b.gaps(c), b.on_time(c), num(freed["uplink"][c], 1), num(freed["edge"][c], 1)]) + r" \\")
        seen.add(label)
    table("tab_ericsson_controls",
          f"Controls of the battery with the derived uplink, for the tasks with much data (50 task sets per row; {b.certified_note([c for c, *_ in controls])}). Mean rate of the link in Mbit/s. Columns as in Table~\\ref{{tab:ericsson}}(a). The downlink rows use the measured downlink goodput as if it were an uplink; they show the error of that substitution and are not a result about uploads. {SA_T}" + b.note("the rows with the same link"),
          "tab:ericsson-controls", "lrlrrrrrrrrrr",
          [r"& & & Mean & Destinations (\%) & \multicolumn{5}{c}{Gap to optimum (\%)} & Critical on & \multicolumn{2}{c}{Without limit (\%)} \\", r"\cmidrule(lr){6-10}\cmidrule(lr){12-13}",
           rf"Link & $N$ & Flight & rate & local/edge/cloud & {GAP_HEAD} & time (\%) & Uplink & Edge \\"], body, sep=3)


def e09() -> None:
    b, body = Battery("E09"), []
    classes = {"stable": (5, 6), "fluctuating": (0, 12), "burst": (8, 10)}
    f = b.first
    for name, windows in classes.items():
        for w in windows:
            for n, thin in ((40, "stratified"), (80, "stratified"), (80, "proportional")):
                c = f"w{w}-n{n}-{thin}"
                body.append(" & ".join([name.capitalize() if (w == windows[0] and n == 40) else "", str(w) if n == 40 else "", str(n), num(f.n_critical.mean()[c], 1), num(f.peak_arrivals_per_s.mean()[c], 1), b.mix(c), *b.gaps(c),
                                        b.on_time(c) if thin == "stratified" else "--", b.on_time(c, k="deadline_all")]) + r" \\")
    table("tab_google",
          f"Arrivals and CPU requests of the Google 2011 trace (50 draws per row, {b.certified_note()}). Critical: mean number of production tasks; the third row of each window keeps the natural share of production tasks. Peak: mean of the largest number of arrivals in one second. On time: arrival order/QFA/optimum. "
          + SA_T + b.note("the 18 rows"),
          "tab:google", "lrrrrrrrrrrrr",
          [r"& & & & & Destinations (\%) & \multicolumn{5}{c}{Gap to optimum (\%)} & \multicolumn{2}{c}{On time (\%)} \\", r"\cmidrule(lr){7-11}\cmidrule(lr){12-13}",
           rf"Class & Window & $N$ & Critical & Peak & local/edge/cloud & {GAP_HEAD} & Critical & All tasks \\"], body, sep=3)


# ----------------------------------------------------------------------------- complete tests (appendix)

def label_of(battery: str, c: str) -> str:
    if battery == "E04":
        head, tail = c.split("-", 1)
        names = {"adv": "critical last", "unc": "independent", "latency_x3": r"latency and waiting $\times3$", "energy_x3": r"energy $\times3$", "comm_x3": r"communication $\times3$", "no_latency": "no latency or waiting",
                 "no_energy": "no energy", "no_comm": "no communication", "dt0.5": "slot of 0.5 s", "dt0.125": "slot of 0.125 s"}
        return f"{head.removeprefix('uplink')} share{'' if head == 'uplink1' else 's'}, {names[tail]}"
    if battery == "E06":
        n, motion, order = c.split("-")
        return f"{n[1:]} tasks, {motion}, {'critical last' if order == 'adv' else 'independent'}"
    if battery == "E06B":
        t, s = c.split("-")
        return {"homtasks": "250 cycles/bit", "hettasks": "25--475 cycles/bit"}[t] + ", " + {"homservers": r"$4\times5$ GHz", "hetservers": "3, 4, 6, 7 GHz", "halfsupply": r"$2\times5$ GHz"}[s]
    if battery == "E07":
        w, n, _ = c.split("-n")[0], c.split("-n")[1].split("-")[0], None
        return f"{WINDOWS[w.replace('_', '/')]}, {n} tasks"
    if battery == "E08":
        flight, regime, n = c.split("-")[:3]
        return f"{'Much' if regime == 'data' else 'Little'} data, {n[1:]} tasks, {FLIGHTS[flight]}"
    w, n, thin = c.split("-")
    return f"Window {w[1:]}, {n[1:]} tasks" + ("" if thin == "stratified" else ", natural share")


def tests() -> None:
    """All paired comparisons with their intervals: three landscape tables for the appendix."""
    blocks = {"a": [("E04", "Shared uplink, bandwidth", lambda c: c.endswith(("-adv", "-unc"))), ("E04", "Shared uplink, cost weights", lambda c: "_x3" in c or "-no_" in c), ("E04", "Shared uplink, slot length", lambda c: "-dt" in c)],
              "b": [("E07", "Measured link, known", lambda c: c.endswith("measured")), ("E07", "Mean rate, constant link", lambda c: c.endswith("constant_mean")), ("E07", "Plan with the mean rate, executed on the measured link", lambda c: c.endswith("executed"))],
              "c": [("E06", "Large tasks, three access points", lambda c: True), ("E06B", "Heterogeneous tasks and servers", lambda c: True), ("E09", "Cluster trace", lambda c: True)],
              "d": [("E08", "Derived uplink known", lambda c: c.count("-") == 2), ("E08", "Measured downlink used as uplink", lambda c: c.endswith("downlink")), ("E08", "Derived uplink halved", lambda c: c.endswith("x0.5")), ("E08", "Derived uplink doubled", lambda c: c.endswith("x2")),
                    ("E08", "Plan with the mean rate, executed on the link of the flight", lambda c: c.endswith("window_mean")), ("E08", "Plan with the link of the other flight, executed on the link of the flight", lambda c: c.endswith("other_flight"))]}
    title = {"a": "battery with a shared uplink", "b": "measured-link battery", "c": "batteries with large tasks, heterogeneous tasks and servers, and the arrivals of a cluster trace", "d": "5G-link battery (much data: 2--6 MB per task, communication scarce with the derived uplink; little data: 0.25--0.75 MB, processing scarce)"}
    assert {b: part for part, entries in blocks.items() for b, _, _ in entries} == TESTS
    for part, entries in blocks.items():
        body, opposite = [], False
        for k, (battery, heading, member) in enumerate(entries):
            b = Battery(battery)
            order = [c for c in dict.fromkeys(b.p.index.get_level_values(0)) if member(c)]
            body += ([r"\midrule"] if k else []) + [rf"\multicolumn{{12}}{{l}}{{\emph{{{heading}}}}} \\"]
            for c in order:
                cells = [label_of(battery, c), str(int(b.p.loc[(c, "QFA", "SA")].n))]
                for reference in ("SA", "SA_time"):
                    r = b.p.loc[(c, "QFA", reference)]
                    s = 100 / r.mean_reference
                    opposite |= not r.mean_agrees
                    cells += [num(s * r.mean_diff, 2) + ("" if r.mean_agrees else r"$^{\ddagger}$"), f"[{num(s * r.ci_low, 2)}, {num(s * r.ci_high, 2)}]", pval(r.p_holm), num(r.rank_biserial, 2)]
                r = b.p.loc[(c, "QFA", "BestGreedy")]
                cells += [num(-r.gain_pct, 2), f"{r.improved_pct:.0f}"]
                body.append(" & ".join(cells) + r" \\")
        table(f"tab_physical_tests_{part}",
              f"Paired comparisons of QFA in the {title[part]}. $n$: pairs in which both schedules are feasible. Differences and their 95\\% bootstrap intervals are relative to the mean cost of the reference (\\%), so negative values favor QFA; $p$: Wilcoxon signed-rank test, Holm-corrected within each block; $r_{{\\mathrm{{rb}}}}$: signed rank-biserial effect. SA$_t$ is SA with approximately the run time of QFA. Against the best greedy schedule, which is the start of the search, the share of improved instances (Impr.) is given instead of a test"
              + (". For the executed plans, the best greedy rule is the one with the lowest planned cost, and after execution the QFA plan can be more expensive than the plan of that rule." if part in "bd" else ".") + (r" $^{\ddagger}$: the mean difference and the rank test point in opposite directions." if opposite else ""),
              f"tab:physical-tests-{part}", "lrrrrrrrrrrr",
              [r"& & \multicolumn{4}{c}{QFA vs. SA, same proposals} & \multicolumn{4}{c}{QFA vs. SA$_t$, similar run time} & \multicolumn{2}{c}{QFA vs. best greedy} \\", r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-12}",
               r"Condition & $n$ & Diff. & 95\% CI & $p$ & $r_{\mathrm{rb}}$ & Diff. & 95\% CI & $p$ & $r_{\mathrm{rb}}$ & Diff. & Impr. (\%) \\"], body, env="sidewaystableorg", place="p", sep=4, resize="0.97\\textwidth")


if __name__ == "__main__":
    names = sys.argv[1:]
    for name in names:
        if name == "tests":
            tests()
        else:
            {"E04": e04, "E06": e06, "E06B": e06b, "E07": e07, "E08": e08, "E09": e09}[name]()
            rounding(Battery(name))
