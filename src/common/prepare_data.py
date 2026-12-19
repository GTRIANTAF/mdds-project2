"""Clean train.csv once for the whole team.

    python -m common.prepare_data --zip ~/Downloads/nyc-taxi-trip-duration.zip
                                                 # first time: take train.csv from the Kaggle zip
    python -m common.prepare_data                # data/train.csv -> data/trips_clean.parquet
    python -m common.prepare_data --nrows 50000  # quick try on the first rows
                                                 # -> data/trips_clean_sample.parquet

Also writes data/cleaning_report.json and prints the cleaning table for the report.
With --nrows the outputs go to the *_sample files, so a quick try never overwrites the full data.
"""

import argparse
import time
from pathlib import Path

from . import config
from .data import extract_train_csv, prepare


def output_paths(nrows: int | None, out=None, report=None) -> tuple[Path, Path]:
    """Explicit paths win; otherwise the team's files, or the *_sample files for a --nrows run."""
    if nrows is None:
        default_out, default_report = config.CLEAN_PARQUET, config.CLEANING_REPORT_JSON
    else:
        default_out, default_report = config.SAMPLE_PARQUET, config.SAMPLE_REPORT_JSON
    return Path(out or default_out), Path(report or default_report)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--zip",
        default=None,
        help="Kaggle download (nyc-taxi-trip-duration.zip or train.zip); train.csv is copied to --raw first",
    )
    parser.add_argument("--raw", default=config.RAW_CSV, help="path to Kaggle train.csv")
    parser.add_argument(
        "--out",
        default=None,
        help=f"cleaned parquet output (default {config.CLEAN_PARQUET.name}, or "
        f"{config.SAMPLE_PARQUET.name} with --nrows)",
    )
    parser.add_argument("--report", default=None, help="JSON cleaning report (default next to --out)")
    parser.add_argument("--nrows", type=int, default=None, help="read only the first N rows")
    args = parser.parse_args(argv)
    out, report_path = output_paths(args.nrows, args.out, args.report)

    start = time.perf_counter()
    if args.zip:
        print(f"Extracting train.csv from {args.zip} -> {extract_train_csv(args.zip, args.raw)}")
    report = prepare(args.raw, out, report_path, nrows=args.nrows)
    print(report.to_markdown())
    print(f"\nWrote {out} and {report_path} in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
