"""How many different task sets do the seeds of each published scenario give?

Two seeds that only renumber the tasks describe the same scheduling problem.  The
count ignores the task order; the second count also ignores the cost of late
options, the only place where the random priority weights of critical tasks enter.

Usage: python -m verify.distinct_instances      -> 06_analysis/distinct_instances.csv
"""

from __future__ import annotations

import hashlib

import pandas as pd

from uavsched import legacy_bridge as lb
from uavsched.runner import ROOT, load_config


def fingerprint(inst, late_costs: bool) -> str:
    items = []
    for i in range(inst.n_tasks):
        own = range(inst.opt_ptr[i], inst.opt_ptr[i + 1])
        options = []
        for o in own:
            load = sorted((int(inst.res[c]), int(inst.unit[c]) if hasattr(inst, "unit") else 0, int(a)) for c, a in zip(inst.load_cell[inst.load_ptr[o]:inst.load_ptr[o + 1]], inst.load_amt[inst.load_ptr[o]:inst.load_ptr[o + 1]]))
            late = inst.completion[o] > inst.deadline[i]
            options.append((int(inst.kind[o]), int(inst.dest[o]), int(inst.slot[o]), int(inst.completion[o]), None if late and not late_costs else round(float(inst.obj[o]), 9), len(load), sum(x[2] for x in load)))
        items.append(repr((int(inst.release[i]), int(inst.deadline[i]), bool(inst.critical[i]), options)))
    return hashlib.sha1("".join(sorted(items)).encode()).hexdigest()


def main() -> None:
    rows = []
    for battery in lb.BATTERIES:
        for c in lb.configs(battery):
            n = 30 if battery == "overload" else 50
            sets = [lb.make(c, c["seed_start"] + k) for k in range(n)]
            rows.append({"battery": battery, "scenario": lb.LABELS[c["name"]], "tasks": sets[0].n_tasks, "seeds": n,
                         "distinct_with_priorities": len({fingerprint(s, True) for s in sets}), "distinct_task_sets": len({fingerprint(s, False) for s in sets})})
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "06_analysis" / "distinct_instances.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
