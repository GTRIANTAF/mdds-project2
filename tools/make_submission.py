"""Build the submission ZIP from every file git tracks or would track: `python tools/make_submission.py`.

The data never goes in (Kaggle's rules let participants use train.csv, not pass it on);
the README says how to download it.
"""

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_MB = 20


def files_to_ship() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted(n for n in set(out.splitlines()) if (REPO_ROOT / n).is_file())


def _size_mb(name: str) -> float:
    path = REPO_ROOT / name
    return path.stat().st_size / 2**20 if path.is_file() else 0.0


def check(names: list[str]) -> None:
    """Safety net: no data files, no huge files."""
    bad = [n for n in names if n.startswith("data/") and n != "data/README.md"]
    bad += [n for n in names if n not in bad and _size_mb(n) > MAX_FILE_MB]
    if bad:
        raise SystemExit("Refusing to build the ZIP, these must not be shipped:\n  " + "\n  ".join(bad))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=REPO_ROOT / "dist" / "mdds-project2.zip", type=Path)
    args = parser.parse_args(argv)

    names = files_to_ship()
    check(names)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(REPO_ROOT / n, f"mdds-project2/{n}")
    print(f"Wrote {args.out} ({len(names)} files, {args.out.stat().st_size / 2**20:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
