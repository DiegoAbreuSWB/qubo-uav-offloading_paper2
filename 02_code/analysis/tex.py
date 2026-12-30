"""Helpers that turn recorded results into LaTeX tables and pgfplots figures.

Everything is written to 07_figures_tables; the manuscript script copies from there,
so no number in a generated table or figure is typed by hand.
"""

from __future__ import annotations

import math

from uavsched.runner import ROOT

OUT = ROOT / "07_figures_tables"
NAMES = {"tiny_exact": "Tiny", "small_medium": "Small-M", "small_high": "Small-H", "medium_high": "Medium-H", "larger_high": "Large-H",
         "multi_edge_medium": "ME-M", "multi_edge_high": "ME-H", "het_small": "HET-S", "het_medium": "HET-M", "het_high": "HET-H",
         "overload_small": "Overload-S", "overload_medium": "Overload-M", "overload_multiedge": "Overload-ME"}
# One colour and one mark per method, the same as in the figures of the submitted paper.
STYLE = {"Arrival": "plotRed,mark=*", "BestGreedy": "plotGreen,mark=diamond*", "SA": "plotBlue,mark=x", "QFA": "black,mark=o", "MILP": "plotGray,mark=triangle*",
         "Local": "plotOrange,mark=square*", "Uniform": "plotGray,mark=triangle*"}
LABEL = {"Arrival": "Arrival order", "BestGreedy": "Best greedy", "SA": "SA", "QFA": "QFA", "MILP": "Optimum", "Local": "Local search", "Uniform": "Uniform sampling"}


def num(v, digits: int = 2, plus: bool = False) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    s = f"{v:+.{digits}f}" if plus else f"{v:.{digits}f}"
    if float(s) == 0:
        s = s.replace("-", "").replace("+", "")
    return "$" + s.replace("-", "-") + "$" if s[0] in "+-" else s


def pval(p) -> str:
    if p is None or math.isnan(p):
        return "--"
    if p >= 0.9995:
        return "1"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def ci(low, high, digits: int = 2) -> str:
    return f"[{num(low, digits)}, {num(high, digits)}]"


def write(name: str, text: str) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.tex").write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")
    print("wrote", name)


def table(name: str, caption: str, label: str, columns: str, header: list[str], body: list[str], note: str = "", env: str = "tableorg", place: str = "!htbp", resize: bool | str = True, sep: float | None = None) -> None:
    panels(name, caption, label, [("", columns, header, body, resize)], note, env, place, sep)


def panels(name: str, caption: str, label: str, blocks: list[tuple], note: str = "", env: str = "tableorg", place: str = "!htbp", sep: float | None = None) -> None:
    """One float with one or more tabulars, each (title, columns, header, body, resize to the text width or to the given width)."""
    parts = [rf"\begin{{{env}}}[{place}]", r"\tablebodyfont", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}"]
    if sep is not None:
        parts.append(rf"\setlength{{\tabcolsep}}{{{sep:g}pt}}")
    for k, (title, columns, header, body, resize) in enumerate(blocks):
        inner = "\n".join([rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *header, r"\midrule", *body, r"\bottomrule", r"\end{tabular}"])
        if resize:
            inner = f"\\resizebox{{{resize if isinstance(resize, str) else r'\textwidth'}}}{{!}}{{%\n" + inner + "%\n}"
        if title:
            parts.append(("\\par\\medskip\n" if k else "") + rf"{{\raggedright {title}\par}}\smallskip")
        parts.append(inner)
    if note:
        parts.append(rf"\footnotetext{{{note}}}")
    parts.append(rf"\end{{{env}}}")
    write(name, "\n".join(parts))


def coords(xs, ys, low=None, high=None) -> str:
    out = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        if y is None or (isinstance(y, float) and math.isnan(y)):
            continue
        s = f"({x},{y:.5g})"
        if low is not None:
            s += f" +- (0,{high[i] - y:.5g}) -= (0,{y - low[i]:.5g})"
        out.append(s)
    return " ".join(out)
