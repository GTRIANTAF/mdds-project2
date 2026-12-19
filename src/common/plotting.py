"""One plot style for every figure in the report.

Usage::

    from common.plotting import load_results, plot_scaling, THEORY

    df = load_results("bench/results/rtree3d.csv")
    plot_scaling(
        df[df.operation.isin(["build_insert", "build_str"])],
        theory={"build_insert": ("n log n", THEORY["n log n"]),
                "build_str": ("n log n", THEORY["n log n"])},
        title="3D R-tree build time",
        out="rtree3d_build.png",
    )

``theory`` draws a dashed reference curve c * g(x) for a series. The
constant c is fitted to that series' measurements (least squares on the log
scale), so the curve shows whether the *shape* of the growth matches.

Theory functions of two arguments, g(n, k), are output-sensitive: k is the measured output_size.
``colors={"build_str": PALETTE[0]}`` keeps a series' colour the same in every figure.
"""

import inspect
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES_DIR

# Okabe-Ito palette: readable for colour-blind readers and in greyscale print.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

THEORY: dict[str, Callable[..., np.ndarray]] = {
    "1": lambda n: np.ones_like(n, dtype=float),
    "log n": lambda n: np.log2(n),
    "sqrt n": lambda n: np.sqrt(n),
    "n": lambda n: np.asarray(n, dtype=float),
    "n log n": lambda n: n * np.log2(n),
    "n^2": lambda n: np.asarray(n, dtype=float) ** 2,
    # output-sensitive, called as g(n, k)
    "log n + k": lambda n, k: np.log2(n) + k,
    "(n+k) log n": lambda n, k: (n + k) * np.log2(n),
    "n k": lambda n, k: np.asarray(n, dtype=float) * np.maximum(k, 1),
}


def uses_output_size(g: Callable) -> bool:
    return len(inspect.signature(g).parameters) == 2


AXIS_LABELS = {
    "n": "n (number of trips)",
    "time_s": "time (s)",
    "peak_mem_mb": "peak memory (MB)",
    "output_size": "output size k",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (6.0, 4.0),
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "lines.linewidth": 1.6,
            "lines.markersize": 5,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
        }
    )


def load_results(*paths) -> pd.DataFrame:
    """Concatenate one or more results CSVs written by common.bench."""
    frames = [pd.read_csv(p, dtype={"parameter": str}) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df["parameter"] = df["parameter"].fillna("")
    return df


def fit_constant(x, y, g: Callable, k=None) -> float:
    """c minimising the log-scale error of y ~ c * g(x) (or c * g(x, k))."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    gx = np.asarray(g(x, np.asarray(k, dtype=float)) if k is not None else g(x), dtype=float)
    ok = (y > 0) & (gx > 0)
    if not ok.any():
        return float("nan")
    return float(np.exp(np.mean(np.log(y[ok]) - np.log(gx[ok]))))


def plot_scaling(
    df: pd.DataFrame,
    *,
    x: str = "n",
    y: str = "time_s",
    series: str = "operation",
    theory: dict[str, tuple[str, Callable]] | None = None,
    title: str = "",
    xlabel: str | None = None,
    ylabel: str | None = None,
    loglog: bool = True,
    out: str | Path | None = None,
    ax=None,
    colors: dict[str, str] | None = None,
):
    """Line plot of ``y`` against ``x``, one line per value of ``series``.

    Rows with the same (series, x) are averaged by median. ``out`` is a file
    name inside report/figures/ (or an absolute path). Returns the Axes.
    """
    apply_style()
    own_figure = ax is None
    if own_figure:
        _, ax = plt.subplots()
    theory = theory or {}

    groups = df.groupby(series, sort=False) if series else [("", df)]
    for i, (name, part) in enumerate(groups):
        cols = [y] if y == "output_size" or "output_size" not in part else [y, "output_size"]
        agg = part.groupby(x, as_index=False)[cols].median().sort_values(x)
        color = (colors or {}).get(name, PALETTE[i % len(PALETTE)])
        ax.plot(agg[x], agg[y], marker=MARKERS[i % len(MARKERS)], color=color, label=str(name))
        if name in theory:
            label, g = theory[name]
            if uses_output_size(g):
                k = agg["output_size"].to_numpy(dtype=float)
                c = fit_constant(agg[x], agg[y], g, k)
                xs = agg[x].to_numpy(dtype=float)
                ys = c * g(xs, k)
            else:
                c = fit_constant(agg[x], agg[y], g)
                lo, hi = agg[x].min(), agg[x].max()
                xs = np.geomspace(lo, hi, 100) if loglog else np.linspace(lo, hi, 100)
                ys = c * g(xs)
            ax.plot(xs, ys, linestyle="--", color=color, alpha=0.7, label=f"{name}: c·{label}")

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel(xlabel or AXIS_LABELS.get(x, x))
    ax.set_ylabel(ylabel or AXIS_LABELS.get(y, y))
    if title:
        ax.set_title(title)
    ax.legend()

    if out is not None and own_figure:
        out = Path(out)
        if not out.is_absolute():
            out = FIGURES_DIR / out
        out.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(out)
        plt.close(ax.figure)
    return ax
