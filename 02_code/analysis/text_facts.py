"""Numbers quoted in the text of the article that no table shows, computed from the recorded results.

Writes 06_analysis/text_facts.json, one entry per fact, grouped by battery.
Usage: python -m analysis.text_facts
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from uavsched.runner import ROOT, load_config, load_rows

A = ROOT / "06_analysis"
PHYSICAL = ("E04", "E06", "E06B", "E07", "E08", "E09")
EXECUTED = r"-(?:executed|window_mean|other_flight)$"  # plans made without the link of the flight
CONTROL = r"-(executed|constant_mean|window_mean|other_flight|downlink|x0\.5|x2)$"
SLOTS = {"0.5": "uplink2-dt0.5", "0.25": "uplink2-adv", "0.125": "uplink2-dt0.125"}


def span(values, digits: int = 1) -> list[float]:
    v = pd.Series(values).dropna()
    return [round(float(v.min()), digits), round(float(v.max()), digits)]


def optimum(rows: pd.DataFrame, value: str = "cost") -> pd.DataFrame:
    return rows[(rows.method == "MILP") & (rows.milp_status == "optimal")].pivot(index="seed", columns="condition", values=value)


def change(o: pd.DataFrame, new: str, old: str) -> dict:
    t = o[[new, old]].dropna()
    return {"instances": len(t), "change_of_mean_pct": round(100 * (t[new].mean() / t[old].mean() - 1), 2), "lower_in": int((t[new] < t[old]).sum())}


def validation() -> dict:
    r = load_rows("E00_physical")
    r = r[r.battery != "demo"]
    total = {c: int(r[c].sum()) for c in ("options_checked", "option_mismatches", "assignments_checked", "assignments_violating", "assignment_mismatches")}
    return {"instances": len(r), **total, "largest relative error of a cost": float(r[["max_option_error", "max_assignment_error"]].max().max()), "same optimum by enumeration, MILP and branch and bound": int(r.optimum_agrees.astype(bool).sum())}


def e04(r: pd.DataFrame) -> dict:
    refs = load_config("E04")["system"]["refs"]
    o = optimum(r.assign(cost=r.cost + 100 * r.hidden_wait_s / refs["latency_s"]))  # waiting hidden by a coarser release grid is added back
    common = o[list(SLOTS.values())].dropna().index
    s = r[r.condition.isin(SLOTS.values()) & r.seed.isin(common)]
    best = s[s.method == "MILP"].set_index(["condition", "seed"]).cost.rename("optimum")
    s = s.join(best, on=["condition", "seed"])
    s = s.assign(gap=100 * (s.cost / s.optimum - 1), rounding=100 * s.c_rounding_s / s.c_latency_s)
    m = r[r.method == "MILP"]
    ignored = r[r.method == "MILP_ignoring_uplink"]
    return {
        "slot length": {dt: {"instances": len(common), "optimum against 0.25 s (%)": round(100 * (o.loc[common, c].mean() / o.loc[common, SLOTS["0.25"]].mean() - 1), 1),
                             "gap (%)": s[s.condition == c].groupby("method").gap.mean().round(1).drop("MILP").to_dict(),
                             "rounding share of latency (%)": round(float(100 * s[(s.condition == c) & (s.method == "MILP")].c_rounding_s.sum() / s[(s.condition == c) & (s.method == "MILP")].c_latency_s.sum()), 1)} for dt, c in SLOTS.items()},
        "propulsion of the fleet (kJ)": round(float(m.flight_j.mean() / 1000), 1),
        "UAV energy per instance, optimum with two shares (J)": round(float(m[m.condition == "uplink2-adv"].c_uav_j.mean()), 1),
        "instances in which the optimum without the uplink limit exceeds it": ignored.groupby("condition").feasible.apply(lambda v: int((~v.astype(bool)).sum())).to_dict(),
        "mean waiting per task without latency and waiting terms (s)": {c: round(float(m[m.condition == c].c_wait_s.mean() / 24), 2) for c in ("uplink24-no_latency", "uplink2-no_latency")},
    }


def e06(r: pd.DataFrame) -> dict:
    o, m = optimum(r), r[r.method == "MILP"].groupby("condition")
    return {"moving against hovering, independent releases": {n: change(o, f"{n}-moving-unc", f"{n}-hovering-unc") for n in ("n24", "n48")},
            "mean link rate (Mbit/s)": m.mean_rate_mbps.mean().round(0).to_dict(), "propulsion of the fleet (kJ)": (m.flight_j.mean() / 1000).round(1).to_dict(),
            "onboard tasks in the optimal schedules": int(r[r.method == "MILP"].n_local.sum()), "tasks": int(r[r.method == "MILP"][["n_local", "n_edge", "n_cloud"]].sum().sum())}


def e06b(r: pd.DataFrame) -> dict:
    o, out = optimum(r), {}
    m = r[r.method == "MILP"]
    for t in ("homtasks", "hettasks"):
        out[t] = {"unequal servers": change(o, f"{t}-hetservers", f"{t}-homservers"), "half supply": change(o, f"{t}-halfsupply", f"{t}-homservers"),
                  "server energy, unequal against equal (%)": round(100 * (m[m.condition == f"{t}-hetservers"].c_edge_j.mean() / m[m.condition == f"{t}-homservers"].c_edge_j.mean() - 1), 1)}
    return out


def e07(r: pd.DataFrame) -> dict:
    p, s = pd.read_csv(A / "E07_paired.csv"), pd.read_csv(A / "E07_summary.csv")
    x = p[p.condition.str.endswith("executed") & (p.method == "QFA") & (p.reference == "Arrival")]
    k = pd.read_csv(A / "E07_executor_sensitivity.csv")
    gap = s.assign(kind=s.condition.str.rsplit("-", n=1).str[1], cell=s.condition.str.rsplit("-", n=1).str[0]).pivot(index="cell", columns=["kind", "method"], values="gap_pct")
    o = optimum(r[~r.condition.str.endswith("executed")])
    return {"executed plans: QFA cheaper than arrival order by (%)": span(x.gain_pct), "largest corrected p": round(float(x.p_holm.max()), 4), "rows": len(x),
            "gap of arrival order with the known link (%)": gap["measured"].Arrival.round(1).to_dict(), "gap of the EDF plan of the mean rate, executed (%)": gap["executed"].EDF.round(1).to_dict(),
            "QFA with the known link beats the optimal plan of the mean rate in": int((gap["measured"]["QFA"] < gap["executed"]["MILP"]).sum()),
            "controller that knows only the past: change of the mean cost (%)": {m: span(k[k.method == m].change_of_mean_pct) for m in ("MILP", "QFA")},
            "controller that knows only the past: gap of the optimal plan (%)": span(k[k.method == "MILP"].gap_pct),
            "instances without a feasible schedule, proved by the MILP": r[r.milp_status == "infeasible"].drop_duplicates(["condition", "seed"]).groupby("condition").size().to_dict(),
            "optimum with the measured against the constant link (%)": {c[:-9]: change(o, c, c[:-8] + "constant_mean")["change_of_mean_pct"] for c in o.columns if c.endswith("measured")}}


def e08(r: pd.DataFrame) -> dict:
    """Derived uplink of the Ericsson flights: which limit binds, what the link is worth, what the downlink would give."""
    s, p = pd.read_csv(A / "E08_summary.csv"), pd.read_csv(A / "E08_paired.csv")
    known = r[~r.condition.str.contains(EXECUTED)]
    first = known[known.method == "MILP"]
    ok = first[(first.milp_status == "optimal") & (first.status_free_uplink == "optimal") & (first.status_free_edge == "optimal")].groupby("condition")
    free = {k: (100 * (1 - ok[f"optimum_free_{k}"].mean() / ok.milp_cost.mean())).round(1).to_dict() for k in ("uplink", "edge")}
    o = optimum(known)
    gap = s.pivot(index="condition", columns="method", values="gap_pct")
    late = s[s.method == "MILP"].set_index("condition")
    cells = [f"{f}-data-n{n}" for f in ("yaw315", "yaw45") for n in (25, 40)]
    x = p[p.condition.str.contains(EXECUTED) & (p.method == "QFA")]
    k = {"window mean": "window_mean", "other flight": "other_flight"}
    windows = first[first.condition.isin(cells[::2])].groupby(["condition", "flight_window"]).mean_rate_mbps.first().unstack()
    return {
        "instances without a feasible schedule, proved by the MILP": known[known.milp_status == "infeasible"].drop_duplicates(["condition", "seed"]).groupby("condition").size().to_dict(),
        "MILP status": first.groupby("condition").milp_status.value_counts().unstack(fill_value=0).to_dict("index"),
        "status without a limit": {q: first[f"status_free_{q}"].value_counts().to_dict() for q in ("uplink", "edge")},
        "optimal cost saved without the limit (%)": free,
        "optimum with the measured downlink used as uplink, against the derived uplink (%)": {c: change(o, f"{c}-downlink", c)["change_of_mean_pct"] for c in cells},
        "optimum with the derived rate halved and doubled (%)": {c: {q: change(o, f"{c}-{q}", c)["change_of_mean_pct"] for q in ("x0.5", "x2")} for c in cells if c.endswith("n25")},
        "eight times the data for the same work, change of the optimum (%)": {c: change(o, c, c.replace("data", "work"))["change_of_mean_pct"] for c in cells},
        "mean rate per window (Mbit/s)": {c: [round(float(v), 1) for v in row] for c, row in windows.iterrows()},
        "gap of the executed optimal plan (%)": {q: {c: round(float(gap.MILP[f"{c}-{v}"]), 1) for c in cells} for q, v in k.items()},
        "gap with the known link (%)": {c: gap.loc[c, ["Arrival", "Cost", "EDF", "Priority", "BestGreedy", "Local", "SA", "SA_time", "QFA"]].round(1).to_dict() for c in cells},
        "gap of the executed plans of the rules (%)": {q: {c: gap.loc[f"{c}-{v}", ["Arrival", "BestGreedy", "SA", "QFA", "MILP"]].round(1).to_dict() for c in cells} for q, v in k.items()},
        "executed plans: QFA against arrival order, gain (%) and corrected p": {c: [round(float(g), 1), float(f"{q:.2g}")] for c, g, q in x[x.reference == "Arrival"][["condition", "gain_pct", "p_holm"]].itertuples(index=False)},
        "executed plans: QFA against SA, corrected p": {c: float(f"{q:.2g}") for c, q in x[x.reference == "SA"][["condition", "p_holm"]].itertuples(index=False)},
        "late critical tasks in the optimum (%)": (100 * (1 - late.deadline_critical)).round(1).to_dict(),
    }


def e09() -> dict:
    p = pd.read_csv(A / "E09_paired.csv")
    g = p[(p.method == "QFA") & (p.reference == "BestGreedy")].set_index("condition")
    return {"QFA against the best greedy rule: gain (%)": g.gain_pct.round(2).to_dict(), "improved (%)": g.improved_pct.to_dict()}


def proposal_rule() -> dict:
    """Significant differences between QFA and SA over the conditions in which every method knows the instance."""
    out = {}
    for b in PHYSICAL:
        p = pd.read_csv(A / f"{b}_paired.csv")
        p = p[(p.method == "QFA") & p.reference.isin(["SA", "SA_time"])]
        kind = p.condition.str.extract(CONTROL)[0].fillna("main")
        for (k, ref), g in p.groupby([kind, "reference"]):
            sig = g[g.p_holm < 0.05]
            out.setdefault("equal proposals" if ref == "SA" else "equal time", {})[f"{b} {k}"] = {
                "conditions": len(g), "favors QFA": int((sig.rank_biserial < 0).sum()), "favors SA": int((sig.rank_biserial > 0).sum()),
                "gain where QFA is favored (%)": span(sig[sig.rank_biserial < 0].gain_pct, 2) if (sig.rank_biserial < 0).any() else None, "loss where SA is favored (%)": span(-sig[sig.rank_biserial > 0].gain_pct, 2) if (sig.rank_biserial > 0).any() else None}
    for d in out.values():
        main = [v for k, v in d.items() if k.endswith("main")]
        d["all physical and trace-driven conditions"] = {k: sum(v[k] for v in main) for k in ("conditions", "favors QFA", "favors SA")}
    return out


def greedy_rules(rows: dict) -> dict:
    """How much of the gain of QFA over arrival order the greedy rules obtain alone.  Per condition, mean over the instances:
    cost reduction of each method against arrival order, and gain of the best greedy rule as a share of that of QFA (ratio
    of mean costs).  Instances in which one of the compared schedules is infeasible are left out."""
    rules = ["Arrival", "Cost", "EDF", "Priority"]
    controlled = load_rows("E05_preference").assign(condition=lambda r: r.arm + "|" + r.battery + "|" + r.config)
    parts = {k: g for k, g in controlled.groupby(["arm", "battery"])}
    parts |= {(b, "main conditions"): r[r.condition.str.extract(CONTROL)[0].isna()] for b, r in rows.items()}
    out = {}
    for (a, b), r in parts.items():
        r = r[r.method.isin([*rules, "QFA"])]
        w = r.assign(cost=r.cost.where(r.feasible.astype(bool))).pivot(index=["condition", "seed"], columns="method", values="cost")
        w["best"] = w[rules].min(axis=1)
        w = w.dropna(subset=["Arrival", "Priority", "QFA"])
        cut = pd.DataFrame({m: 100 * (1 - w[m] / w.Arrival) for m in ("Priority", "best", "QFA")}).groupby(level=0).mean()
        mean = w.groupby(level=0).mean()
        gain = mean.Arrival - mean.QFA
        share = (100 * (mean.Arrival - mean.best) / gain)[gain > 0.01 * mean.Arrival]
        out[f"{a}, {b}"] = {"conditions": len(cut), "lower than arrival order (%)": {m: span(cut[m]) for m in cut}, "best greedy rule, share of the gain of QFA (%), where this gain exceeds 1%": {"conditions": len(share), "range": span(share), "median": round(float(share.median()), 1), "at least half in": int((share >= 50).sum())}}
    return out


def ablation() -> dict:
    """What happens to the proposals under the budget and starting schedule of the primary comparison (19 scenarios)."""
    r = pd.concat([load_rows("E01"), load_rows("E01_draws")], ignore_index=True)
    r = r[(r.start == "best") & (r.budget == "published")]
    g = r.groupby(["scenario", "policy"])[["proposals", "infeasible_proposals", "infeasible_units", "accepted", "accepted_infeasible"]].sum().reset_index()
    kind = np.where(g.scenario.str.startswith("overload"), "overload", np.where(g.scenario.str.startswith("het"), "heterogeneous", "other"))
    sa, qfa = g.policy == "SA", g.policy == "QFA"
    accepted = 100 * g.accepted / g.proposals
    units = g.infeasible_units / g.infeasible_proposals
    return {
        "scenarios": int(g.scenario.nunique()), "chains with a feasible result (%)": round(100 * float(np.mean([np.mean(f) for f in r.feasible])), 3),
        "accepted proposals without overload (%)": {"SA": span(accepted[sa & (kind != "overload")], 2), "QFA": span(accepted[qfa & (kind != "overload")], 2)},
        "accepted proposals under overload (%)": {"SA": span(accepted[sa & (kind == "overload")], 2), "QFA": span(accepted[qfa & (kind == "overload")], 2)},
        "infeasible proposals of SA that are accepted (%)": span(100 * (g.accepted_infeasible / g.infeasible_proposals)[sa], 3),
        "units above the capacity per infeasible proposal of SA": {"unit demand": span(units[sa & (kind != "heterogeneous")], 2), "heterogeneous": span(units[sa & (kind == "heterogeneous")], 2)},
    }


def scalability() -> dict:
    """Deadlines and use of the edge in the sweep at constant pressure; shares over feasible schedules."""
    from analysis.e03 import rows as sweep

    r = sweep()
    r = r[(r.target_pressure > 0) & r.feasible.astype(bool)]
    r = r.assign(critical_on_edge=100 * r.critical_edge / (r.critical_edge + r.critical_local + r.critical_cloud), kind=r.group.map({"core": "adversarial", "order": "independent", "heterogeneous": "heterogeneous"}))
    unit, scarce = r[r.kind != "heterogeneous"], r[r.target_pressure > 1]
    use = scarce[scarce.kind != "heterogeneous"].groupby(["config", "method"]).util_edge.mean().unstack()
    share = scarce.groupby(["kind", "config", "method"]).critical_on_edge.mean().unstack()
    late = 100 * scarce[scarce.kind == "heterogeneous"].groupby(["config", "method"]).deadline_critical.mean().unstack()
    names = {"Arrival": "arrival order", "MILP": "MILP", "BestGreedy": "best greedy rule", "QFA|best|1000": "QFA from the best greedy schedule"}
    return {
        "unit scenarios: schedules in which every deadline is met": f"{int(((unit.deadline_critical == 1) & (unit.deadline_noncritical == 1)).sum())} of {len(unit)}",
        "unit configurations with scarce capacity": len(use), "use of the edge: arrival order minus optimum (percentage points)": span(100 * (use.Arrival - use.MILP), 2),
        "critical tasks processed at the edge (%)": {k: {names[m]: span(share.loc[k][m]) for m in names} for k in ("adversarial", "independent", "heterogeneous")},
        "heterogeneous, scarce capacity: critical deadlines met (%)": {names[m]: span(late[m]) for m in names},
        "heterogeneous: ordinary deadlines met (%)": span(100 * r[r.kind == "heterogeneous"].groupby(["config", "method"]).deadline_noncritical.mean()),
    }


def times(rows: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for b, r in rows.items():
        r = r[~r.condition.str.contains(EXECUTED)]
        median = r.groupby(["condition", "method"]).runtime_s.median().unstack()
        q = r[(r.method == "QFA")]
        m = r[r.method == "MILP"]
        o = m[m.milp_status == "optimal"].groupby("condition")
        out[b] = {"MILP median per condition (s)": span(median.MILP, 3), "MILP longest (s)": round(float(m.runtime_s.max()), 1), "SA median per condition (s)": span(median.SA, 3), "QFA median per condition (s)": span(median.QFA, 3),
                  "draws per QFA proposal": span((q.options_scanned / q.proposals).groupby(q.condition).mean(), 2), "infeasible SA proposals (%)": span(100 * (r[r.method == "SA"].infeasible_proposals / r[r.method == "SA"].proposals).groupby(r[r.method == "SA"].condition).mean()),
                  "rounding share of latency (%)": span(100 * o.c_rounding_s.sum() / o.c_latency_s.sum()), "certified": int((m.milp_status == "optimal").sum()), "instances": len(m)}
    return out


def main() -> None:
    rows = {b: load_rows(b) for b in PHYSICAL}
    facts = {"validation of the physical models": validation(), "E01": ablation(), "E03": scalability(), "E04": e04(rows["E04"]), "E06": e06(rows["E06"]), "E06B": e06b(rows["E06B"]), "E07": e07(rows["E07"]), "E08": e08(rows["E08"]), "E09": e09(), "QFA against SA": proposal_rule(), "greedy rules against QFA": greedy_rules(rows), "run time and search (batteries run in parallel)": times(rows)}
    (A / "text_facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(facts, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
