"""Benchmark harness: median time, peak memory, one CSV format for everyone.

Usage::

    from common.bench import Benchmark

    bench = Benchmark("bench/results/rtree3d.csv")
    for n in sizes:
        pts = ...
        bench.run("rtree3d", "build_str", n, lambda: RTree.bulk_load(pts))
        tree = RTree.bulk_load(pts)
        bench.run("rtree3d", "range_count", n, lambda: tree.count(lo, hi),
                  parameter="selectivity=1%")

How it measures:

* **Time** is ``time.perf_counter`` around the call, repeated ``repeats``
  times; the median is recorded. ``gc.collect()`` runs before each repeat.
* **Memory** is measured in one extra run under ``tracemalloc``, because
  tracemalloc slows Python code down several times and would distort the
  timings. It records the peak of memory allocated *during the call*
  (numpy buffers included), in MB. Pass ``measure_memory=False`` to skip it
  for very long runs.
* ``setup`` (optional) runs before every repeat and is not timed. Use it
  when the call changes its input, e.g. delete needs a fresh tree each
  time: ``setup=lambda: build_tree(pts)`` and ``fn=lambda tree: tree.delete(p)``.
  With a setup, ``fn`` receives the setup's return value.

Each result is appended to the CSV as soon as it is measured, so a crash
late in a long run keeps the earlier rows.
"""

import csv
import gc
import statistics
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .config import REPEATS

COLUMNS = ["structure", "operation", "n", "parameter", "time_s", "peak_mem_mb", "output_size"]


@dataclass
class Result:
    structure: str
    operation: str
    n: int
    parameter: str
    time_s: float
    peak_mem_mb: float | None
    output_size: int | None


def default_output_size(result: Any) -> int | None:
    """len() of the result, the value itself if it is an int, else None."""
    if isinstance(result, bool) or result is None:
        return None
    if isinstance(result, int):
        return result
    try:
        return len(result)
    except TypeError:
        return None


def _call(fn: Callable, setup: Callable | None):
    if setup is None:
        return fn, ()
    return fn, (setup(),)


def time_call(fn: Callable, setup: Callable | None = None, repeats: int = REPEATS):
    """Median wall time of ``fn`` over ``repeats`` runs; returns (seconds, last result)."""
    times = []
    result = None
    for _ in range(repeats):
        f, args = _call(fn, setup)
        gc.collect()
        start = time.perf_counter()
        result = f(*args)
        times.append(time.perf_counter() - start)
    return statistics.median(times), result


def peak_memory_mb(fn: Callable, setup: Callable | None = None) -> float:
    """Peak MB allocated while ``fn`` runs (setup excluded)."""
    f, args = _call(fn, setup)
    gc.collect()
    tracemalloc.start()
    try:
        base, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        f(*args)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return max(peak - base, 0) / 2**20


class Benchmark:
    """Runs measurements and appends them to one results CSV."""

    def __init__(
        self,
        csv_path,
        repeats: int = REPEATS,
        measure_memory: bool = True,
        verbose: bool = True,
    ):
        self.csv_path = Path(csv_path)
        self.repeats = repeats
        self.measure_memory = measure_memory
        self.verbose = verbose
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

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
    ) -> Result:
        repeats = self.repeats if repeats is None else repeats
        measure_memory = self.measure_memory if measure_memory is None else measure_memory

        seconds, result = time_call(fn, setup, repeats)
        size = output_size(result)
        del result
        mem = peak_memory_mb(fn, setup) if measure_memory else None

        row = Result(structure, operation, int(n), str(parameter), seconds, mem, size)
        self._append(row)
        if self.verbose:
            mem_txt = "" if mem is None else f"  {mem:9.2f} MB"
            out_txt = "" if size is None else f"  out={size:,}"
            par_txt = f" [{parameter}]" if parameter else ""
            print(f"{structure:>14} {operation:<18} n={n:>9,}{par_txt}  {seconds:10.4f} s{mem_txt}{out_txt}")
        return row

    def _append(self, row: Result) -> None:
        new_file = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(asdict(row))
