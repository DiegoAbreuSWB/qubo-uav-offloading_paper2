"""Figures of the external inputs: measured uplink of the three flight windows, uplink derived from the 5G flights, and arrivals of the trace windows.

Usage: python -m analysis.fig_inputs
"""

import json

import numpy as np
import pandas as pd

from analysis.tex import write
from uavsched.runner import ROOT

P = ROOT / "04_data" / "processed"
TITLES = {"2022-01-13/w1": "January flight", "2022-03-11/w1": "March flight, first", "2022-03-11/w2": "March flight, second"}


def steps(y) -> str:
    """Only the points where the value changes, plus the end, for a constant plot."""
    keep = [0] + [k for k in range(1, len(y)) if y[k] != y[k - 1]]
    return " ".join(f"({k},{y[k]:g})" for k in keep) + f" ({len(y)},{y[-1]:g})"


def outages(lost) -> list[tuple[int, int]]:
    """Intervals of seconds in which the radio was disconnected for at least half of the second."""
    edge = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(lost) >= 0.5, [0]])))
    return list(zip(edge[::2], edge[1::2]))


if __name__ == "__main__":
    links = json.loads((P / "flypaw" / "windows.json").read_text(encoding="utf-8"))["windows"]
    arrivals = {int(k): v for k, v in json.loads((P / "google2011" / "arrivals_per_minute.json").read_text(encoding="utf-8")).items()}
    classes = pd.read_csv(P / "google2011" / "windows.csv")
    top = max(max(w["mbps"]) for w in links)
    out = [r"\begin{tikzpicture}", r"\begin{groupplot}[", r"group style={group size=3 by 1,horizontal sep=0.85cm},", "academicPlot,",
           r"width=0.37\textwidth,height=0.17\textheight,xmin=0,xmax=150,ymin=0,xlabel={Time (s)},ymax=" + f"{5 * np.ceil(top / 5 + 0.2):g}" + ",", "]"]
    for i, w in enumerate(links):
        options = [rf"title={{({'abc'[i]}) {TITLES[w['id']]}}}"] + (["ylabel={Goodput (Mbit/s)}"] if i == 0 else [])
        out.append(rf"\nextgroupplot[{','.join(options)}]")
        out += [rf"\fill[gray!28] (axis cs:{a},0) rectangle (axis cs:{b},{5 * np.ceil(top / 5 + 0.2):g});" for a, b in outages(w["lost"])]
        out.append(rf"\addplot[const plot,plotBlue,thick] coordinates {{{steps(w['mbps'])}}};")
    out += [r"\end{groupplot}", r"\end{tikzpicture}"]
    write("fig_links", "\n".join(out))

    # Uplink rate that the 5G-link battery derives from the received power, as means of two seconds; bars on top: 5G leg down.
    from batteries.e08_ericsson import CFG, DATA, uplink

    step, per_window = round(2 / DATA["slot_s"]), round(DATA["window_s"] / DATA["slot_s"])
    end, top = DATA["windows"] * DATA["window_s"], 80
    out = [r"\begin{tikzpicture}", r"\begin{axis}[academicPlot,", rf"width=\textwidth,height=0.22\textheight,xmin=0,xmax={end:g},ymin=0,ymax={top},xtick={{{','.join(f'{k * DATA["window_s"]:g}' for k in range(DATA['windows'] + 1))}}},",
           "xlabel={Time since the first window (s)},ylabel={Uplink (Mbit/s)},", r"legend style={at={(0.5,1.03)},anchor=south,legend columns=2,cells={anchor=west,font=\footnotesize}}]"]
    for (flight, label), color, level in zip((("yaw315", "September flight"), ("yaw45", "October flight")), ("plotBlue", "plotOrange"), (0.965, 0.915)):
        rsrp = np.array(DATA["flights"][flight]["nr_rsrp_dbm"], dtype=float)
        rate = uplink(rsrp, CFG["uplink_model"]) / 1e6
        assert len(rate) == DATA["windows"] * per_window
        mean = rate.reshape(-1, step).mean(axis=1)
        out.append(rf"\addplot[{color},thick] coordinates {{{' '.join(f'({(k + 0.5) * step * DATA["slot_s"]:g},{v:.3g})' for k, v in enumerate(mean))}}};")
        out.append(rf"\addlegendentry{{{label}}}")
        down = np.flatnonzero(np.diff(np.concatenate([[0], np.isnan(rsrp).astype(int), [0]])))
        out += [rf"\draw[{color},line width=2.5pt] (axis cs:{a * DATA['slot_s']:g},{level * top:g}) -- (axis cs:{b * DATA['slot_s']:g},{level * top:g});" for a, b in zip(down[::2], down[1::2])]
        print(flight, "mean", rate.mean().round(1), "max of 2-s means", mean.max().round(1), "5G interruptions", len(down) // 2, "seconds", np.isnan(rsrp).sum() * DATA["slot_s"])
    out += [r"\end{axis}", r"\end{tikzpicture}"]
    write("fig_ericsson", "\n".join(out))

    colors = {"stable": "plotBlue", "fluctuating": "plotOrange", "burst": "plotRed"}
    out = [r"\begin{tikzpicture}", r"\begin{axis}[academicPlot,", r"width=0.62\textwidth,height=0.24\textheight,xmin=0,xmax=60,ymin=0,ymax=100,", "xlabel={Time in the window (trace minutes)},ylabel={Tasks submitted (\\%)},",
           r"legend style={at={(1.03,0.5)},anchor=west,cells={anchor=west,font=\footnotesize}}]"]
    for name, color in colors.items():
        for style, k in zip(("solid", "densely dashed"), classes[classes["class"] == name].window):
            y = 100 * np.cumsum(arrivals[k]) / np.sum(arrivals[k])
            out.append(rf"\addplot[{color},thick,{style}] coordinates {{(0,0) {' '.join(f'({t + 1},{v:.4g})' for t, v in enumerate(y))}}};")
            out.append(rf"\addlegendentry{{{name.capitalize()}, hour {k}}}")
    out += [r"\end{axis}", r"\end{tikzpicture}"]
    write("fig_arrivals", "\n".join(out))
    print(classes[classes["class"] != "not selected"][["window", "tasks", "mean_per_min", "cv", "peak_to_mean", "critical_share", "class"]].round(3).to_string(index=False))
