"""Clean train.csv once for the whole team.

    python -m common.prepare_data --zip ~/Downloads/nyc-taxi-trip-duration.zip
                                                 # first time: take train.csv from the Kaggle zip
    python -m common.prepare_data                # data/train.csv -> data/trips_clean.parquet
    python -m common.prepare_data --nrows 50000  # quick try on the first rows

Also writes data/cleaning_report.json and prints the cleaning table, which
goes into the report's preprocessing chapter.
"""

import argparse
import time

from . import config
from .data import extract_train_csv, prepare


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--zip",
        default=None,
        help="Kaggle download (nyc-taxi-trip-duration.zip or train.zip); train.csv is copied to --raw first",
    )
    parser.add_argument("--raw", default=config.RAW_CSV, help="path to Kaggle train.csv")
    parser.add_argument("--out", default=config.CLEAN_PARQUET, help="cleaned parquet output")
    parser.add_argument("--report", default=config.CLEANING_REPORT_JSON, help="JSON cleaning report")
    parser.add_argument("--nrows", type=int, default=None, help="read only the first N rows")
    args = parser.parse_args(argv)

    start = time.perf_counter()
    if args.zip:
        print(f"Extracting train.csv from {args.zip} -> {extract_train_csv(args.zip, args.raw)}")
    report = prepare(args.raw, args.out, args.report, nrows=args.nrows)
    print(report.to_markdown())
    print(f"\nWrote {args.out} and {args.report} in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
