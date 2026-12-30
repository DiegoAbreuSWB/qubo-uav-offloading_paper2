"""Tables with every parameter of the controlled scenarios, from 03_configs/controlled_scenarios.json.

The file is compared with the generating programs by tests/test_controlled.py.

Usage: python -m analysis.report_controlled      -> tab_generator_sizes, tab_generator_times, tab_generator_costs
"""

from __future__ import annotations

import math

from analysis.tex import table
from uavsched.controlled import SPEC

GROUPS = {"main": "Main", "heterogeneous": "Heterogeneous", "non_adversarial": "Non-adversarial", "overload": "Overload", "cloud_relief": "Cloud relief"}


def g(v) -> str:
    return f"{v:g}"


def three(d: dict) -> str:
    return "/".join(g(d[k]) for k in ("low", "normal", "critical"))


def leave(pair: list, symbol: str) -> str:
    fixed, slope = pair
    return f"${g(fixed)}" + (rf"+{g(slope)}\,{symbol}$" if slope else "$")


def sizes() -> None:
    body = []
    for battery, title in GROUPS.items():
        body.append(rf"\multicolumn{{10}}{{l}}{{\textit{{{title}}}}} \\")
        for name, s in SPEC["scenarios"].items():
            if s["battery"] != battery:
                continue
            uavs = SPEC["tasks"]["cloud_relief"]["uavs"][name] if battery == "cloud_relief" else max(3, math.ceil(s["tasks"] / 2))
            body.append(" & ".join([name, f"{s['tasks']} ({s['critical']})", str(s["slots"]), str(s["servers"]), str(s["edge_capacity"]), str(uavs), str(s["local_capacity"]), "--" if battery in ("overload", "cloud_relief") else s["setting"].capitalize(), str(s["proposals_per_restart"]), str(s["seeds"])]) + r" \\")
    table("tab_generator_sizes",
          "Size, setting, and search budget of the controlled scenarios. Capacities are units per slot of one server or one UAV. The setting \\emph{high} shortens the deadlines of ordinary tasks and, in the main scenarios, raises the onboard cost of critical tasks (Tables~\\ref{tab:generator-times} and~\\ref{tab:generator-costs}); it is not the edge pressure of Section~\\ref{sec:results-scalability}, and the overload and cloud-relief scenarios have their own deadlines and costs. Proposals are per restart, with three restarts. In the MIXED scenarios the number of critical tasks varies around the stated value.",
          "tab:generator-sizes", "lrrrrrrlrr", [r" & Tasks & & & Edge & & Onboard & & & \\", r"Scenario & (critical) & Slots & Servers & capacity & UAVs & capacity & Setting & Proposals & Seeds \\"], body, place="p")


def times() -> None:
    s = r"$s=\max(1,\lfloor K/3\rfloor)$"
    late = r"$\min(K-1,\,s+i \bmod (K-s))$"  # preferred slot of the critical tasks

    def heading(text: str) -> str:
        return rf"\multicolumn{{5}}{{l}}{{{text}}} \\"

    body = [
        heading(r"\textit{Main and heterogeneous scenarios, first sweep, and pressure-controlled sweep with adversarial releases}"),
        r"Ordinary & $i \bmod (K-1)$ & 0 & medium: $K$ & 1, 2 \\",
        r" & & & high: $\min(K,\max(k^*+2,K-1))$ & \\",
        rf"Critical & {late} & $k^*-1$ & $\min(K,k^*+1)$ & $[8,11]$ \\ \addlinespace",
        heading(r"\textit{Overload}"),
        r"Ordinary & $i \bmod (K-1)$ & 0 & $\min(K,r+2)$ & 1, 2 \\",
        rf"Critical & {late} & $k^*-1$ & $\min(K,r+1)$ & $[8,11]$ \\ \addlinespace",
        heading(r"\textit{Cloud relief}"),
        r"Ordinary & $s,\,s-1,\,s+1$ in turn & 0 or $k^*-1$ in turn & $\min(K+1,k^*+3)$ & 1, 2 \\",
        rf"Critical & {late} & $k^*-1$ & $\min(K+1,k^*+2)$ & $[9,12]$ \\ \addlinespace",
        heading(r"\textit{RANDOM, and pressure-controlled sweep with priorities independent of the release}"),
        r"Both & uniform in $\{r,\ldots,K-1\}$ & uniform in $\{0,\ldots,K-2\}$ & $r+{}$uniform in $\{1,\ldots,K-r\}$ & 1, 2; $[8,11]$ \\ \addlinespace",
        heading(r"\textit{UNIFORM}"),
        r"Both & uniform in $\{r,\ldots,K-1\}$ & $\lfloor j(K-1)/(N-1)\rfloor$ & $K$ & 1, 2; $[8,11]$ \\ \addlinespace",
        heading(r"\textit{MIXED:} each task from the RANDOM or the main rule with probability $1/2$")]
    table("tab_generator_times",
          rf"Release, deadline, and priority in the controlled scenarios. $N$: number of tasks; $i$: index of the task within its class (ordinary or critical); $j$: index of the task in the instance, with the ordinary tasks first, or with the classes in random order under the RANDOM, UNIFORM, and MIXED rules; both indices start at 0. Task $j$ belongs to UAV $j \bmod U$, where $U$ is the number of UAVs (Table~\ref{{tab:generator-sizes}}). $k^*$: preferred edge slot; {s} except in the cloud-relief scenarios, where $s=\max(1,\lfloor K/2\rfloor)$. A task meets its deadline when it ends no later than the start of slot $\tau$. Medium and high: setting of Table~\ref{{tab:generator-sizes}}; the scalability sweeps use medium. Ordinary tasks alternate between priorities 1 (low) and 2 (normal), which are shuffled under the RANDOM and UNIFORM rules; the priority of a critical task is drawn uniformly from the interval. The preferred server is $e^*=i \bmod |\mathcal{{E}}|$, or $j \bmod |\mathcal{{E}}|$ under the RANDOM and UNIFORM rules, which assign the classes to the tasks at random. Ties in the release order are decided by the task number, which is $j$ under the RANDOM, UNIFORM, and MIXED rules and a random permutation of $j$ in the other scenarios.",
          "tab:generator-times", "lllll", [r"Class & Preferred slot $k^*$ & Release $r$ & Deadline $\tau$ & Priority \\"], body, place="p", sep=4)


def costs() -> None:
    columns, rows = [], {}
    drawn = SPEC["tasks"]["heterogeneous"]["p"]
    assert sorted(SPEC["tasks"]["heterogeneous"]["c"]) == [1, 1, 2]  # stated in the caption
    for key, title in {"main": "Main", "heterogeneous": "Heterogeneous", "overload": "Overload", "cloud_relief": "Cloud relief"}.items():
        c = SPEC["costs"][key]
        columns.append(title)
        length = "/".join(str(c["duration"][k]) for k in ("edge", "local", "cloud")) if isinstance(c["duration"], dict) else "/".join(rf"{drawn[k][0]}--{drawn[k][-1]}" for k in ("edge", "local", "cloud"))
        for name, value in [
                ("Edge: base", three(c["edge"])),
                (r"Edge: other server, $e\neq e^*$", leave(c["server"], r"|e-e^*|")),
                (r"Edge: other start slot, $k\neq k^*$", leave(c["slot"], r"|k-k^*|")),
                ("Onboard: base", three(c["local"]) + (rf" ({g(c['local_high']['critical'])})" if "local_high" in c else "")),
                ("Onboard: per slot of waiting", g(c["wait"]["local"])),
                ("Cloud: base", three(c["cloud"])),
                ("Cloud: per slot of waiting", g(c["wait"]["cloud"])),
                ("Per slot of lateness, times priority", f"{g(c['late']['ordinary'])}/{g(c['late']['critical'])}"),
                ("Duration in slots, edge/onboard/cloud", length)]:
            rows.setdefault(name, []).append(value)
    table("tab_generator_costs",
          r"Assignment cost and duration in the controlled scenarios. Main: also the non-adversarial scenarios and the scalability sweeps with unit tasks. Heterogeneous: also the sweep with heterogeneous tasks. Base costs are given for low-priority/normal/critical tasks, with the value of the setting high in parentheses. The cost of an edge option is its base cost, plus the charge for a server other than the preferred one, plus the charge for a start slot other than the preferred one; its waiting is not charged. Lateness is charged for ordinary/critical tasks with every destination. In the heterogeneous scenarios one duration per task is drawn for each kind of destination, so that it is the same on all edge servers, and the demand is 1 with probability $2/3$ and 2 with probability $1/3$; there, the demand multiplies the cost without lateness.",
          "tab:generator-costs", "lrrrr", [" & ".join(["", *columns]) + r" \\"], [" & ".join([name, *values]) + r" \\" for name, values in rows.items()], place="p", sep=4)


if __name__ == "__main__":
    sizes()
    times()
    costs()
