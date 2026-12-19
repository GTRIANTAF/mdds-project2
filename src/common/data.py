"""Load, clean and sample the NYC taxi trips (train.csv).

One cleaning function for the whole team, so every task works on the same
rows. Run it once with ``python -m common.prepare_data``; afterwards every
task calls :func:`load_trips`.

Cleaning rules, applied in this order (each row is counted under the first
rule that drops it):

1. a required column is missing
2. duplicate ``id`` (the first occurrence is kept)
3. a timestamp cannot be parsed
4. ``trip_duration <= 0``
5. ``dropoff_ts - pickup_ts != trip_duration`` (inconsistent record)
6. pickup outside ``NYC_BBOX``
7. dropoff outside ``NYC_BBOX``
8. ``passenger_count == 0`` (only when ``DROP_ZERO_PASSENGERS`` is True)

Rows that stay but are marked:

* ``duration_outlier``: ``trip_duration > DURATION_OUTLIER_S``
* ``speed_outlier``: straight-line speed above ``SPEED_OUTLIER_KMH`` (impossible records)
* ``zero_length``: pickup and dropoff coordinates are identical

Columns added for the other tasks:

* ``pickup_ts``, ``dropoff_ts``: int64 seconds (see ``common.timeutil``)
* ``pickup_x/y``, ``dropoff_x/y``: UTM 18N metres (task 4)
* ``distance_km``: haversine pickup-to-dropoff distance (task 3), a straight
  line, not the driven distance
"""

import io
import json
import shutil
import warnings
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .geo import haversine_km, lonlat_to_utm
from .timeutil import parse_ts_column

# Exact float parsing, so pandas 2 and 3 give bit-identical coordinates (pandas 3 does it by default).
_EXACT_FLOATS = {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}

RAW_COLUMNS = [
    "id",
    "vendor_id",
    "pickup_datetime",
    "dropoff_datetime",
    "passenger_count",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "store_and_fwd_flag",
    "trip_duration",
]

CLEAN_COLUMNS = [
    "id",
    "vendor_id",
    "passenger_count",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "pickup_ts",
    "dropoff_ts",
    "trip_duration",
    "store_and_fwd",
    "pickup_x",
    "pickup_y",
    "dropoff_x",
    "dropoff_y",
    "distance_km",
    "duration_outlier",
    "speed_outlier",
    "zero_length",
]


@dataclass
class CleaningReport:
    """What :func:`clean` did, for the report's preprocessing chapter."""

    rows_raw: int
    rows_clean: int = 0
    dropped: dict = field(default_factory=dict)  # rule -> rows dropped
    flagged: dict = field(default_factory=dict)  # flag -> rows flagged
    settings: dict = field(default_factory=dict)

    def to_markdown(self) -> str:
        lines = [
            "| Step | Rows |",
            "|---|---:|",
            f"| Raw rows | {self.rows_raw:,} |",
        ]
        lines += [f"| Dropped: {rule} | {n:,} |" for rule, n in self.dropped.items()]
        lines.append(f"| **Rows after cleaning** | **{self.rows_clean:,}** |")
        lines += [f"| Flagged (kept): {name} | {n:,} |" for name, n in self.flagged.items()]
        return "\n".join(lines)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def extract_train_csv(zip_path, out_path=config.RAW_CSV) -> Path:
    """Copy train.csv out of a Kaggle download into ``out_path``.

    Accepts the whole-competition download (``nyc-taxi-trip-duration.zip``,
    which holds train.zip, test.zip and sample_submission.zip) or
    ``train.zip`` on its own. Only train.csv is read; nothing else is unpacked.
    """
    with zipfile.ZipFile(zip_path) as outer:
        if "train.zip" in outer.namelist():  # whole-competition download: one zip per file
            with zipfile.ZipFile(io.BytesIO(outer.read("train.zip"))) as inner:
                return _copy_train_csv(inner, zip_path, out_path)
        return _copy_train_csv(outer, zip_path, out_path)


def _copy_train_csv(archive: zipfile.ZipFile, zip_path, out_path) -> Path:
    names = archive.namelist()
    matches = [n for n in names if n.rsplit("/", 1)[-1] == "train.csv"]
    if len(matches) != 1:
        raise ValueError(f"expected one train.csv in {zip_path}, found {names}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(matches[0]) as src, out_path.open("wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    return out_path


def load_raw(path=config.RAW_CSV, nrows: int | None = None) -> pd.DataFrame:
    """Read train.csv as it is on Kaggle."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for how to download it.")
    return pd.read_csv(path, nrows=nrows, usecols=RAW_COLUMNS, **_EXACT_FLOATS)


def _in_bbox(lon: pd.Series, lat: pd.Series) -> pd.Series:
    b = config.NYC_BBOX
    return lon.between(b["lon_min"], b["lon_max"]) & lat.between(b["lat_min"], b["lat_max"])


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply the cleaning rules in the module docstring.

    Returns the cleaned frame (columns ``CLEAN_COLUMNS``, index 0..n-1) and
    a report of how many rows each rule dropped or flagged.
    """
    report = CleaningReport(
        rows_raw=len(raw),
        settings={
            "nyc_bbox": dict(config.NYC_BBOX),
            "duration_outlier_s": config.DURATION_OUTLIER_S,
            "speed_outlier_kmh": config.SPEED_OUTLIER_KMH,
            "drop_zero_passengers": config.DROP_ZERO_PASSENGERS,
            "utm_zone": config.UTM_ZONE,
            "timestamps": "local NYC wall clock as seconds since 1970-01-01, no DST conversion",
        },
    )
    df = raw[RAW_COLUMNS]

    def drop(mask, rule: str):
        report.dropped[rule] = int(np.asarray(mask).sum())
        return df.loc[~np.asarray(mask)]

    df = drop(df.isna().any(axis=1), "missing value in a required column")
    df = drop(df["id"].duplicated(keep="first"), "duplicate id (first kept)")

    pickup_ts, ok_p = parse_ts_column(df["pickup_datetime"])
    dropoff_ts, ok_d = parse_ts_column(df["dropoff_datetime"])
    df = df.assign(pickup_ts=pickup_ts, dropoff_ts=dropoff_ts)
    df = drop(~(ok_p & ok_d), "unparseable timestamp")

    df = drop(df["trip_duration"] <= 0, "trip_duration <= 0")
    df = drop(
        (df["dropoff_ts"] - df["pickup_ts"]) != df["trip_duration"],
        "dropoff - pickup != trip_duration",
    )
    df = drop(
        ~_in_bbox(df["pickup_longitude"], df["pickup_latitude"]),
        "pickup outside NYC bounding box",
    )
    df = drop(
        ~_in_bbox(df["dropoff_longitude"], df["dropoff_latitude"]),
        "dropoff outside NYC bounding box",
    )
    if config.DROP_ZERO_PASSENGERS:
        df = drop(df["passenger_count"] == 0, "passenger_count == 0")

    plon = df["pickup_longitude"].to_numpy(np.float64)
    plat = df["pickup_latitude"].to_numpy(np.float64)
    dlon = df["dropoff_longitude"].to_numpy(np.float64)
    dlat = df["dropoff_latitude"].to_numpy(np.float64)
    px, py = lonlat_to_utm(plon, plat)
    dx, dy = lonlat_to_utm(dlon, dlat)

    out = pd.DataFrame(
        {
            "id": df["id"].astype(str).to_numpy(),
            "vendor_id": df["vendor_id"].to_numpy(np.int8),
            "passenger_count": df["passenger_count"].to_numpy(np.int8),
            "pickup_longitude": plon,
            "pickup_latitude": plat,
            "dropoff_longitude": dlon,
            "dropoff_latitude": dlat,
            "pickup_ts": df["pickup_ts"].to_numpy(np.int64),
            "dropoff_ts": df["dropoff_ts"].to_numpy(np.int64),
            "trip_duration": df["trip_duration"].to_numpy(np.int64),
            "store_and_fwd": (df["store_and_fwd_flag"] == "Y").to_numpy(),
            "pickup_x": np.atleast_1d(px),
            "pickup_y": np.atleast_1d(py),
            "dropoff_x": np.atleast_1d(dx),
            "dropoff_y": np.atleast_1d(dy),
            "distance_km": np.atleast_1d(haversine_km(plon, plat, dlon, dlat)),
        }
    )
    out["duration_outlier"] = out["trip_duration"] > config.DURATION_OUTLIER_S
    speed_kmh = out["distance_km"] / (out["trip_duration"] / 3600)  # duration > 0 here
    out["speed_outlier"] = speed_kmh > config.SPEED_OUTLIER_KMH
    out["zero_length"] = (plon == dlon) & (plat == dlat)
    report.flagged = {
        f"trip_duration > {config.DURATION_OUTLIER_S} s (duration_outlier)": int(out["duration_outlier"].sum()),
        f"straight-line speed > {config.SPEED_OUTLIER_KMH:g} km/h (speed_outlier)": int(out["speed_outlier"].sum()),
        "pickup == dropoff coordinates (zero_length)": int(out["zero_length"].sum()),
    }
    report.rows_clean = len(out)
    return out[CLEAN_COLUMNS], report


def prepare(
    raw_path=config.RAW_CSV,
    out_path=config.CLEAN_PARQUET,
    report_path=config.CLEANING_REPORT_JSON,
    nrows: int | None = None,
) -> CleaningReport:
    """Read train.csv, clean it, write the parquet file and the JSON report."""
    raw = load_raw(raw_path, nrows=nrows)
    if nrows is None and len(raw) != config.EXPECTED_RAW_ROWS:
        warnings.warn(
            f"{raw_path} has {len(raw):,} trips, but Kaggle's train.csv has "
            f"{config.EXPECTED_RAW_ROWS:,}. Re-download it (see data/README.md); "
            "otherwise your results will not match the team's.",
            stacklevel=2,
        )
    cleaned, report = clean(raw)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(out_path, index=False)
    report.save(report_path)
    return report


def load_trips(
    n: int | None = None,
    seed: int = config.SEED,
    columns: list[str] | None = None,
    path=config.CLEAN_PARQUET,
) -> pd.DataFrame:
    """Load ``n`` cleaned trips (all when ``n`` is None) in a seeded random order.

    The rows are a fixed permutation of the cleaned file, cut to the first
    ``n``. So for the same seed, smaller samples are prefixes of larger ones
    (the 10k sample is inside the 50k sample), which keeps the scaling
    experiments comparable.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m common.prepare_data")
    df = pd.read_parquet(path, columns=columns)
    order = np.random.default_rng(seed).permutation(len(df))
    if n is not None:
        if n > len(df):
            raise ValueError(f"asked for {n:,} trips but the cleaned file has {len(df):,}")
        order = order[:n]
    return df.iloc[order].reset_index(drop=True)
