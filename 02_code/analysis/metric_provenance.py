"""Where the summary numbers on gains and run times come from: definition, sample, unrounded value, value in the article.

Two summaries of a gain of method Q over A are in use, always over instances in which the compared schedules are feasible:
  mean paired gain   mean over the instances of 100 (C_A - C_Q) / C_A
  gain in mean cost  100 (1 - mean C_Q / mean C_A)
The share of the gain of QFA that the best greedy rule obtains is a ratio of mean costs, (A - G) / (A - Q), over the
conditions in which the gain in mean cost of QFA over arrival order exceeds 1%.  G is the cheapest feasible schedule of
the four greedy rules in each instance.  Each number is given under both definitions, so that the choice is visible.

Usage: python -m analysis.metric_provenance   -> 06_analysis/metric_provenance.csv
"""

from __future__ import annotations

import json

import pandas as pd

from analysis.text_facts import CONTROL, PHYSICAL
from uavsched.runner import ROOT, load_rows

A = ROOT / "06_analysis"
RULES = ["Arrival", "Cost", "EDF", "Priority"]
PAIRED, MEANS, SHARE = "mean paired gain (%)", "gain in mean cost (%)", "ratio of mean costs, (A-G)/(A-Q) (%)"


def gains(rows: pd.DataFrame) -> pd.DataFrame:
    """Per condition: both summaries for the pairs of methods used in the text."""
    r = rows[rows.method.isin([*RULES, "QFA"])]
    w = r.assign(cost=r.cost.where(r.feasible.astype(bool))).pivot(index=["condition", "seed"], columns="method", values="cost")
    w["Best"] = w[RULES].min(axis=1)
    out = {}
    for name, a, q in (("QFA/Arrival", "Arrival", "QFA"), ("Priority/Arrival", "Arrival", "Priority"), ("Best/Arrival", "Arrival", "Best"), ("QFA/Best", "Best", "QFA")):
        x = w[[a, q]].dropna() if q != "Best" else w[[a, q, "QFA"]].dropna()
        g, m = x.groupby(level=0), x.groupby(level=0).mean()
        out[name, PAIRED] = 100 * ((x[a] - x[q]) / x[a]).groupby(level=0).mean()
        out[name, MEANS] = 100 * (1 - m[q] / m[a])
        out[name, "n"] = g.size()
    c = w.dropna(subset=["Arrival", "QFA"]).groupby(level=0)
    m, p = c.mean(), c.apply(lambda x: pd.Series({"b": (100 * (x.Arrival - x.Best) / x.Arrival).mean(), "q": (100 * (x.Arrival - x.QFA) / x.Arrival).mean()}))
    out["share", MEANS] = (100 * (m.Arrival - m.Best) / (m.Arrival - m.QFA)).where(100 * (1 - m.QFA / m.Arrival) > 1)
    out["share", PAIRED] = (100 * p.b / p.q).where(p.q > 1)
    return pd.DataFrame(out)


def main() -> None:
    lines = []

    def add(indicator, definition, battery, subset, cases, value, published, source):
        lines.append({"indicator": indicator, "definition": definition, "battery": battery, "subset": subset, "cases": cases, "value": value, "in the article": published, "source": source})

    def spread(name, table, subset, battery, source, texts):
        for how in (PAIRED, MEANS):
            v = table[name, how].dropna()
            add(name.replace("/", " over ") if name != "share" else "share of the gain of QFA obtained by the best greedy rule", how if name != "share" else f"{SHARE}; threshold and share from the {how[:-4]}", battery, subset, len(v),
                f"{v.min():.4f} to {v.max():.4f}" + (f"; at least 50% in {int((v >= 50).sum())}" if name == "share" else ""), texts.get(how, "not used"), source)

    c = load_rows("E05_preference")
    c = c.assign(condition=c.arm + "|" + c.battery + "|" + c.config)
    published = c[c.arm == "published"]
    for group, label in (("main", "seven main scenarios"), ("non_adversarial", "six non-adversarial scenarios")):
        t, src = gains(published[published.battery == group]), "05_runs/E05_preference, arm published"
        spread("QFA/Arrival", t, label, "controlled", src, {PAIRED: "61-82" if group == "main" else "36-51", **({MEANS: "69.6-81.7"} if group == "main" else {})})
        spread("Priority/Arrival", t, label, "controlled", src, {PAIRED: "49-81" if group == "main" else "30-44"})
        if group == "main":
            spread("Best/Arrival", t, label, "controlled", src, {PAIRED: "61.3-81.1"})
            spread("QFA/Best", t, label, "controlled", src, {PAIRED: "0-10.43"})
            spread("share", t, label, "controlled", src, {MEANS: "94-100"})
    spread("share", gains(published[published.battery != "sweep"]), "22 controlled scenarios", "controlled", "05_runs/E05_preference, arm published", {MEANS: "87-100"})
    n = c[(c.arm == "no_preference") & (c.battery == "sweep") & c.method.isin(RULES) & c.feasible.astype(bool)]
    best = n.groupby(["condition", "seed"]).agg(cost=("cost", "min"), optimum=("optimum", "first"))
    gap = 100 * (best.cost / best.optimum - 1)
    add("best greedy rule, gap to the optimum without preferred slots and servers", "mean over the instances of the gap (%)", "scalability control", "8 configurations, 240 instances", 8, f"{gap.groupby(level=0).mean().min():.4f} to {gap.groupby(level=0).mean().max():.4f}; single instance at most {gap.max():.4f}", "on average within 0.6", "05_runs/E05_preference, arm no_preference")
    parts = []
    for b in PHYSICAL:
        r = load_rows(b)
        parts.append(r[r.condition.str.extract(CONTROL)[0].isna()].assign(condition=lambda x, b=b: b + "|" + x.condition))
    t, src = gains(pd.concat(parts)), "05_runs/" + ", ".join(PHYSICAL)
    label = "main conditions, both schedules feasible"
    spread("QFA/Arrival", t, label, "physical and trace-driven", src, {})
    spread("Priority/Arrival", t, label, "physical and trace-driven", src, {PAIRED: "from -17 to 62"})
    spread("QFA/Best", t, label, "physical and trace-driven", src, {PAIRED: "up to 19"})
    spread("share", t, label, "physical and trace-driven", src, {MEANS: "44-100; at least half in 49 of 53", PAIRED: "at least half in 48 of 51"})
    facts = json.loads((A / "text_facts.json").read_text(encoding="utf-8"))
    rule = next(v for v in facts.values() if isinstance(v, dict) and "equal proposals" in v)
    for kind, text in (("equal proposals", "21 and 0 of 69"), ("equal time", "6 and 10 of 69")):
        x = rule[kind]["all physical and trace-driven conditions"]
        add("conditions in which the test favors QFA / SA, " + ("equal proposals" if kind == "equal proposals" else "approximately equal run time"), "Wilcoxon signed-rank test, Holm-corrected in the family of each battery, p < 0.05", "physical and trace-driven", "main conditions", x["conditions"], f"{x['favors QFA']} / {x['favors SA']}", text, "06_analysis/E*_paired.csv")
    a = pd.read_csv(A / "achieved_times.csv")
    for b, g in a.groupby(a.battery.where(a.battery.isin(["E01_time", "E03"]), "physical and trace-driven"), sort=False):
        text = {"E01_time": "0.98-1.03", "E03": "0.71-1.23 (estimated)"}.get(b, "0.95-1.27")
        add("run time of SA_t divided by that of QFA", "median over the instances of a condition" + ("; estimate from another session, scaled to the final number of proposals" if b == "E03" else ""), b, "all conditions" if b != "E03" else "start: best greedy schedule", len(g), f"{g.ratio.min():.4f} to {g.ratio.max():.4f}", text, "06_analysis/achieved_times.csv")
    add("run time of SA_t divided by that of QFA", "not available: the run time of QFA with the repeated draw was not recorded", "E03", "start: arrival order", 0, "", "stated as not checked", "05_runs/E03_controls, 05_runs/E03_equal_time")
    f = json.loads((A / "plan_fallbacks.json").read_text(encoding="utf-8"))
    for b in ("E07", "E08"):
        x = f[b]
        add("executed plans in which a task was placed by the third rule", "count", b, "all methods", x["plans executed"], f"{x['plans with rule 2']} (feasible: {x['of these feasible']})", "stated in the section on information", "06_analysis/plan_fallbacks.json")
    d = pd.DataFrame(lines)
    d.to_csv(A / "metric_provenance.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 100)
    print(d[["indicator", "definition", "subset", "cases", "value", "in the article"]].to_string(index=False))


if __name__ == "__main__":
    main()
