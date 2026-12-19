"""bench/run_all.py and tools/make_submission.py are scripts, not packages."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(relpath):
    spec = importlib.util.spec_from_file_location(Path(relpath).stem, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_all_skips_the_example_unless_named():
    run_all = _load("bench/run_all.py")
    assert "bench_example.py" not in [p.name for p in run_all.scripts(None)]
    assert [p.name for p in run_all.scripts(["example"])] == ["bench_example.py"]
    with pytest.raises(SystemExit):
        run_all.scripts(["no_such_task"])


def test_submission_refuses_data_files():
    make = _load("tools/make_submission.py")
    make.check(["README.md", "data/README.md"])
    with pytest.raises(SystemExit):
        make.check(["README.md", "data/train.csv"])
