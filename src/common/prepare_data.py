"""Clean train.csv once for the whole team.

    python -m common.prepare_data                # data/train.csv -> data/trips_clean.parquet
    python -m common.prepare_data --nrows 50000  # quick try on the first rows

Also writes data/cleaning_report.json and prints the cleaning table, which
goes into the report's preprocessing chapter.
"""

import argparse
import time

from . import config
from .data import prepare


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default=config.RAW_CSV, help="path to Kaggle train.csv")
    parser.add_argument("--out", default=config.CLEAN_PARQUET, help="cleaned parquet output")
    parser.add_argument("--report", default=config.CLEANING_REPORT_JSON, help="JSON cleaning report")
    parser.add_argument("--nrows", type=int, default=None, help="read only the first N rows")
    args = parser.parse_args(argv)

    start = time.perf_counter()
    report = prepare(args.raw, args.out, args.report, nrows=args.nrows)
    print(report.to_markdown())
    print(f"\nWrote {args.out} and {args.report} in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
