"""Benchmark harness: median time, peak memory, one CSV format for everyone.

Usage: see bench/bench_example.py and the Benchmarks section of the README.

* Time: median of ``repeats`` runs of ``time.perf_counter``; GC off during the call (it adds 65-100 % to big builds).
* Memory: one extra run under tracemalloc; peak during the call, plus optionally what the result keeps (``size_*`` row).
* ``setup`` runs untimed before every repeat and its value is passed to ``fn`` (e.g. a fresh tree for deletes).
* Rows are appended as measured; ``fresh=True`` starts a new CSV; ``<name>.meta.json`` records the machine.
"""

import argparse
import csv
import gc
import json
import numbers
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import config

COLUMNS = ["structure", "operation", "n", "parameter", "time_s", "peak_mem_mb", "output_size"]


@dataclass
class Result:
    structure: str
    operation: str
    n: int
    parameter: str
    time_s: float | None
    peak_mem_mb: float | None
    output_size: float | None


def default_output_size(result: Any) -> int | None:
    """len() of the result, the value itself if it is an integer, else None."""
    if result is None or isinstance(result, (bool, np.bool_)):
        return None
    if isinstance(result, (numbers.Integral, np.integer)):
        return int(result)
    try:
        return len(result)
    except TypeError:
        return None


def _call(fn: Callable, setup: Callable | None):
    return (fn, ()) if setup is None else (fn, (setup(),))


def time_call(fn: Callable, setup: Callable | None = None, repeats: int = config.REPEATS):
    """Median wall time of ``fn`` over ``repeats`` runs; returns (seconds, last result)."""
    times = []
    result = args = None
    for _ in range(repeats):
        result = args = None  # free the previous repeat's structure before building the next
        f, args = _call(fn, setup)
        gc.collect()
        gc.disable()
        try:
            start = time.perf_counter()
            result = f(*args)
            times.append(time.perf_counter() - start)
        finally:
            gc.enable()
    return statistics.median(times), result


def measure_memory_mb(fn: Callable, setup: Callable | None = None) -> tuple[float, float]:
    """(peak, retained) MB of one run of ``fn``: peak during the call, and what its result still holds."""
    f, args = _call(fn, setup)
    gc.collect()
    tracemalloc.start()
    try:
        base, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        result = f(*args)
        current, peak = tracemalloc.get_traced_memory()
        del result
    finally:
        tracemalloc.stop()
    return max(peak - base, 0) / 2**20, max(current - base, 0) / 2**20


def peak_memory_mb(fn: Callable, setup: Callable | None = None) -> float:
    return measure_memory_mb(fn, setup)[0]


def repeats_for(n: int, repeats: int = config.REPEATS) -> int:
    """Fewer repeats from ``config.LARGE_N`` trips on, where one build takes minutes."""
    return min(repeats, config.LARGE_N_REPEATS) if n >= config.LARGE_N else repeats


def bench_sizes(quick: bool = False, segments: bool = False) -> tuple:
    if segments:
        return config.QUICK_SEGMENT_BENCH_SIZES if quick else config.SEGMENT_BENCH_SIZES
    return config.QUICK_BENCH_SIZES if quick else config.BENCH_SIZES


def results_csv(name: str, quick: bool = False) -> Path:
    """bench/results/<name>.csv, or the git-ignored <name>_quick.csv."""
    return config.RESULTS_DIR / f"{name}{'_quick' if quick else ''}.csv"


def bench_arg_parser(description: str = "") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--quick", action="store_true", help="small sizes, 1 repeat, results in <task>_quick.csv")
    return parser


def run_metadata() -> dict:
    """Machine, versions and git commit of this run, for the report's setup section."""
    import pandas as pd

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=config.REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        commit = ""
    return {
        "started": datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit or None,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "repeats": config.REPEATS,
        "large_n_repeats": [config.LARGE_N, config.LARGE_N_REPEATS],
    }


class Benchmark:
    """Runs measurements and appends them to one results CSV."""

    def __init__(self, csv_path, repeats=config.REPEATS, measure_memory=True, verbose=True, fresh=False):
        self.csv_path = Path(csv_path)
        self.repeats = repeats
        self.measure_memory = measure_memory
        self.verbose = verbose
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if fresh:
            self.csv_path.unlink(missing_ok=True)
        self.csv_path.with_suffix(".meta.json").write_text(json.dumps(run_metadata(), indent=2), encoding="utf-8")

    def run(
        self,
        structure: str,
        operation: str,
        n: int,
        fn: Callable,
        *,
        parameter: str = "",
        setup: Callable | None = None,
        output_size: Callable[[Any], int | None] = default_output_size,
        repeats: int | None = None,
        measure_memory: bool | None = None,
        retained_operation: str | None = None,
        batch: int = 1,
    ) -> Result:
        """Measure ``fn``; ``batch``: operations per call (time_s is per op); ``retained_operation``: add a size row."""
        repeats = repeats_for(n, self.repeats) if repeats is None else repeats
        measure_memory = self.measure_memory if measure_memory is None else measure_memory
        if batch != 1:
            parameter = f"{parameter};batch={batch}" if parameter else f"batch={batch}"

        seconds, result = time_call(fn, setup, repeats)
        size = output_size(result)
        del result
        peak = retained = None
        if measure_memory or retained_operation:
            peak, retained = measure_memory_mb(fn, setup)

        row = self._append(Result(structure, operation, int(n), parameter, seconds / batch, peak, size))
        if retained_operation:
            self._append(Result(structure, retained_operation, int(n), parameter, None, retained, None))
        return row

    def run_queries(
        self,
        structure: str,
        operation: str,
        n: int,
        query: Callable,
        queries: Iterable,
        *,
        parameter: str = "",
        output_size: Callable[[Any], int | None] = default_output_size,
        repeats: int | None = None,
        measure_memory: bool | None = None,
    ) -> Result:
        """Time a batch of queries (tuples are unpacked into ``query``); records time and mean output per query."""
        queries = list(queries)
        if not queries:
            raise ValueError("run_queries needs at least one query")

        def one_batch():
            return sum(output_size(query(*q) if isinstance(q, tuple) else query(q)) or 0 for q in queries)

        repeats = repeats_for(n, self.repeats) if repeats is None else repeats
        measure_memory = self.measure_memory if measure_memory is None else measure_memory
        seconds, total = time_call(one_batch, None, repeats)
        peak = peak_memory_mb(one_batch) if measure_memory else None
        parameter = f"{parameter};q={len(queries)}" if parameter else f"q={len(queries)}"
        return self._append(
            Result(structure, operation, int(n), parameter, seconds / len(queries), peak, total / len(queries))
        )

    def _append(self, row: Result) -> Result:
        new_file = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(asdict(row))
        if self.verbose:
            mem = "" if row.peak_mem_mb is None else f"  {row.peak_mem_mb:9.2f} MB"
            out = "" if row.output_size is None else f"  out={row.output_size:,.6g}"
            par = f" [{row.parameter}]" if row.parameter else ""
            t = "" if row.time_s is None else f"  {row.time_s:10.6f} s"
            print(f"{row.structure:>14} {row.operation:<18} n={row.n:>9,}{par}{t}{mem}{out}")
        return row
