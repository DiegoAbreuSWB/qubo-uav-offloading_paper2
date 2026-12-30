"""Run times that the comparisons at equal run time actually reached, read from the recorded runs.

SA_t receives a number of proposals fixed beforehand by a time ratio, so its run time equals that of QFA only
approximately.  This program runs nothing: it divides the recorded run times.

* E01_time: both methods in one process, nothing else running; one value per instance is the median of its 10 chains.
* Physical and trace-driven batteries: QFA and SA_t of an instance ran one after the other in one job, with up to ten
  jobs in parallel.  Only the 69 main conditions are used, in which every method knows the instance.
* Scalability sweep: the SA_t runs used in the paper (E03_equal_time) belong to another session than those of QFA, with
  another number of parallel jobs, so their seconds are not comparable.  E03_controls has both methods in one job, SA_t
  with the first time ratios.  Its recorded ratio is multiplied by the proposals of the final SA_t over those of the
  first.  This is possible only from the best greedy schedule: from arrival order QFA was recorded with the listing of all
  options, which takes longer than the repeated draw that the comparison charges.

Usage: python -m analysis.achieved_times   -> 06_analysis/achieved_times.csv, 06_analysis/achieved_times.json, tab_achieved_times
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analysis.e03_controls import stored
from analysis.tex import num, table
from analysis.text_facts import CONTROL, PHYSICAL
from uavsched.runner import CONFIGS, ROOT, RUNS, load_rows

A = ROOT / "06_analysis"
TITLES = {"E04": "Components and uplink", "E06": "Large tasks", "E06B": "Heterogeneous servers", "E07": "Measured link", "E08": "5G link", "E09": "Cluster trace"}
COLUMNS = ["battery", "condition", "seed", "QFA", "SA_time", "ratio"]


def controlled() -> pd.DataFrame:
    r = load_rows("E01_time")
    r = r[r.kind == "run"]
    r = r.assign(ms=[float(np.median(e)) for e in r.elapsed_ms], condition=[f"{s}/{b:g} ms" for s, b in zip(r.scenario, r.budget_ms)])
    w = r.pivot(index=["condition", "k"], columns="policy", values="ms").reset_index()
    return pd.DataFrame({"battery": "E01_time", "condition": w.condition, "seed": w.k, "QFA": w.QFA, "SA_time": w.SA, "ratio": w.SA / w.QFA})


def physical(battery: str) -> pd.DataFrame:
    r = load_rows(battery)
    r = r[r.method.isin(["QFA", "SA_time"]) & r.condition.str.extract(CONTROL)[0].isna()]
    w = 1000 * r.pivot(index=["condition", "seed"], columns="method", values="runtime_s").dropna()
    return w.assign(battery=battery, ratio=w.SA_time / w.QFA).reset_index()[COLUMNS]


def sweep() -> pd.DataFrame:
    first, final = (json.loads((CONFIGS / f"{b}.time_ratio.json").read_text(encoding="utf-8"))["ratio"] for b in ("E03_controls", "E03_equal_time"))
    r = stored(("E03_controls", "E03_controls_large"))
    r = r[(r.arm == "warm") & r.method.isin(["QFA", "SA_time"]) & r.config.isin(final)]
    w = 1000 * r.pivot(index=["config", "seed"], columns="method", values="runtime_s")
    more = np.array([final[c]["best"] / first[c]["best"] for c in w.index.get_level_values(0)])
    w["SA_time"] *= more
    return w.assign(battery="E03", ratio=w.SA_time / w.QFA).reset_index().rename(columns={"config": "condition"})[COLUMNS]


def decisions(battery: str) -> pd.Series:
    """Result of the paired test of QFA against SA_t in each condition."""
    if battery == "E03":
        p = pd.read_csv(A / "E03_equal_time.csv")
        return p[p.start == "best"].set_index("config").better_full
    if battery == "E01_time":
        p = pd.read_csv(A / "E01_time_paired.csv")
        p["condition"] = [f"{s}/{b:g} ms" for s, b in zip(p.scenario, p.budget_ms)]
    else:
        p = pd.read_csv(A / f"{battery}_paired.csv")
        p = p[(p.method == "QFA") & (p.reference == "SA_time")]
    p = p.set_index("condition")
    return pd.Series(np.where(p.p_holm >= 0.05, "n.s.", np.where(p.rank_biserial < 0, "QFA", "SA")), index=p.index)


def workers(battery: str) -> int:
    return json.loads((RUNS / battery / "run_info.json").read_text(encoding="utf-8"))["workers"]


def main() -> None:
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    data = {"E01_time": controlled(), "E03": sweep(), **{b: physical(b) for b in PHYSICAL}}
    out, facts, body = [], {}, []
    for battery, d in data.items():
        c = d.groupby("condition").agg(instances=("ratio", "size"), qfa_ms=("QFA", "median"), sa_t_ms=("SA_time", "median"), ratio=("ratio", "median")).reset_index()
        c.insert(0, "battery", battery)
        c["favored"] = c.condition.map(decisions(battery))
        assert c.favored.notna().all()
        out.append(c)
        low, high = d.ratio.quantile([0.05, 0.95])
        facts[battery] = {"conditions": len(c), "instances": len(d), "median ratio": round(d.ratio.median(), 3), "condition medians": [round(c.ratio.min(), 3), round(c.ratio.max(), 3)], "5-95% of the instances": [round(low, 2), round(high, 2)],
                          "conditions with less time for SA_t": int((c.ratio < 1).sum()), "favored": {k: {"conditions": len(g), "ratios": sorted(g.ratio.round(2))} for k, g in c[c.favored != "n.s."].groupby("favored")}}
        title = {"E01_time": r"Controlled scenarios (Table~\ref{tab:equal-time})", "E03": "Scalability sweep, best greedy start$^{a}$"}.get(battery, TITLES.get(battery))
        digits = 1 if battery == "E01_time" else 0
        body.append(" & ".join([title, str(len(c)), "2 or 10" if battery == "E03" else str(workers(battery)), f"{num(c.qfa_ms.min(), digits)}--{num(c.qfa_ms.max(), digits)}", f"{num(c.sa_t_ms.min(), digits)}--{num(c.sa_t_ms.max(), digits)}",
                                num(d.ratio.median(), 2), f"{num(c.ratio.min(), 2)}--{num(c.ratio.max(), 2)}", f"{num(low, 2)}--{num(high, 2)}", str(int((c.ratio < 1).sum()))]) + r" \\")
    result = pd.concat(out, ignore_index=True)
    result.to_csv(A / "achieved_times.csv", index=False)
    p = result[result.battery.isin(PHYSICAL)]
    facts["physical and trace-driven"] = {"conditions": len(p), "condition medians": [round(p.ratio.min(), 3), round(p.ratio.max(), 3)], "less time for SA_t": int((p.ratio < 1).sum()),
                                          **{f"favors {k}": {"conditions": len(g), "less time for SA_t": int((g.ratio < 1).sum()), "ratios": sorted(g.ratio.round(2))} for k, g in p[p.favored != "n.s."].groupby("favored")}}
    (A / "achieved_times.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
    print(json.dumps(facts, indent=1))
    table("tab_achieved_times",
          "Run times reached in the comparisons at approximately equal run time, from the records of the runs. Ratio: run time of SA$_t$ (SA in the controlled scenarios) divided by that of QFA on the same instance, so a value above 1 means that SA had more time. Conditions: combinations of scenario and run time, configurations, or conditions of the battery; run times are the smallest and largest median per condition. Processes: number that ran in parallel. Last column: conditions in which the median ratio is below 1. $^{a}$~The final SA$_t$ runs belong to a session with another load, so their seconds are not comparable. The values come from the session in which both methods ran in one job, with the time of SA$_t$ scaled to its final number of proposals. From arrival order no run time of QFA with the repeated draw was recorded.",
          "tab:achieved-times", "lrrrrrrrr", [r" & & & \multicolumn{2}{c}{Run time (ms)} & \multicolumn{3}{c}{Ratio SA$_t$/QFA} & Less time \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
           r"Comparison & Conditions & Processes & QFA & SA$_t$ & Median & By condition & 5--95\% of instances & for SA$_t$ \\"], body, sep=4)


if __name__ == "__main__":
    main()
