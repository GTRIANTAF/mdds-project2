"""Run every bench/bench_<task>.py in its own process: `python bench/run_all.py [--quick] [--only rtree3d]`."""

import argparse
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent


def scripts(only: list[str] | None) -> list[Path]:
    """The bench scripts to run; bench_example.py only when named."""
    if only:
        paths = [BENCH_DIR / f"bench_{name}.py" for name in only]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"no such bench script: {', '.join(missing)}")
        return paths
    return [p for p in sorted(BENCH_DIR.glob("bench_*.py")) if p.name != "bench_example.py"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="pass --quick to every script")
    parser.add_argument("--only", nargs="+", metavar="TASK", help="e.g. rtree3d intervals")
    args = parser.parse_args(argv)

    failed = []
    for script in scripts(args.only):
        print(f"\n=== {script.name} ===", flush=True)
        if subprocess.call([sys.executable, str(script)] + (["--quick"] if args.quick else [])) != 0:
            failed.append(script.name)
    print(f"\nFailed: {', '.join(failed)}" if failed else "\nAll bench scripts finished.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
