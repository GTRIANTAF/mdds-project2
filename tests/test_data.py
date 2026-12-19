import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common import config
from common.data import CLEAN_COLUMNS, clean, extract_train_csv, load_raw, load_trips, prepare
from common.geo import haversine_km
from common.prepare_data import output_paths


def _with_bad_rows(raw_rows) -> pd.DataFrame:
    """100 valid trips, then one bad row per cleaning rule."""
    df = raw_rows(100)
    good = df.iloc[0].copy()

    def bad(i, **changes):
        row = good.copy()
        row["id"] = f"bad{i}"
        for k, v in changes.items():
            row[k] = v
        return row

    rows = [
        bad(1, pickup_longitude=np.nan),
        df.iloc[5].copy(),  # duplicate id
        bad(2, pickup_datetime="2016-13-45 99:00:00"),
        bad(3, trip_duration=0),
        bad(4, trip_duration=int(good["trip_duration"]) + 7),
        bad(5, pickup_longitude=0.0, pickup_latitude=0.0),
        bad(6, dropoff_latitude=41.5),
        bad(7, passenger_count=0),
    ]
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def test_each_rule_drops_exactly_its_row(raw_rows):
    cleaned, report = clean(_with_bad_rows(raw_rows))
    assert report.rows_raw == 108
    assert list(report.dropped.values()) == [1] * 8
    assert report.rows_clean == len(cleaned) == 100
    assert not cleaned["id"].str.startswith("bad").any()
    assert cleaned["id"].is_unique


def test_clean_output_schema_and_values(raw_rows):
    raw = raw_rows(500)
    cleaned, _ = clean(raw)
    assert list(cleaned.columns) == CLEAN_COLUMNS
    assert cleaned.index.tolist() == list(range(len(cleaned)))
    assert cleaned["pickup_ts"].dtype == np.int64
    assert (cleaned["dropoff_ts"] - cleaned["pickup_ts"] == cleaned["trip_duration"]).all()
    expected = haversine_km(
        raw["pickup_longitude"], raw["pickup_latitude"], raw["dropoff_longitude"], raw["dropoff_latitude"]
    )
    np.testing.assert_allclose(cleaned["distance_km"], expected)
    # UTM 18N eastings around Manhattan are ~580-600 km
    assert cleaned["pickup_x"].between(560_000, 620_000).all()


def test_flags_are_set_but_rows_kept(raw_rows):
    raw = raw_rows(10)
    raw.loc[0, "trip_duration"] = config.DURATION_OUTLIER_S + 1
    raw.loc[0, "dropoff_datetime"] = (
        pd.Timestamp(raw.loc[0, "pickup_datetime"]) + pd.Timedelta(seconds=config.DURATION_OUTLIER_S + 1)
    ).strftime("%Y-%m-%d %H:%M:%S")
    raw.loc[1, ["dropoff_longitude", "dropoff_latitude"]] = raw.loc[1, ["pickup_longitude", "pickup_latitude"]].values
    # row 2: about 5 km in 7 seconds
    raw.loc[2, "trip_duration"] = 7
    raw.loc[2, "dropoff_datetime"] = (pd.Timestamp(raw.loc[2, "pickup_datetime"]) + pd.Timedelta(seconds=7)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    cleaned, report = clean(raw)
    assert len(cleaned) == 10
    assert cleaned["duration_outlier"].tolist()[:3] == [True, False, False]
    assert cleaned["zero_length"].tolist()[:3] == [False, True, False]
    assert cleaned["speed_outlier"].tolist()[:3] == [False, False, True]
    assert list(report.flagged.values()) == [1, 1, 1]


def test_speed_outlier_threshold(raw_rows):
    cleaned, _ = clean(raw_rows(200))
    speed = cleaned["distance_km"] / (cleaned["trip_duration"] / 3600)
    assert (cleaned["speed_outlier"] == (speed > config.SPEED_OUTLIER_KMH)).all()
    assert not cleaned["speed_outlier"].any()  # the fixture's trips are slow


def test_load_raw_parses_floats_exactly(tmp_path, raw_rows):
    # The float32-looking strings of train.csv; pandas 2's default parser is
    # off in the last bit for many of them, round_trip parsing is exact.
    rng = np.random.default_rng(1)
    lon = (-74.0 + rng.random(2000) * 0.3).astype(np.float32).astype(np.float64)
    text = [f"{v:.15f}" for v in lon]
    raw = raw_rows(2000)
    raw["pickup_longitude"] = text
    path = tmp_path / "train.csv"
    raw.to_csv(path, index=False)
    parsed = load_raw(path)["pickup_longitude"].to_numpy()
    assert parsed.tolist() == [float(t) for t in text]


def test_report_markdown_lists_every_rule(raw_rows):
    _, report = clean(_with_bad_rows(raw_rows))
    md = report.to_markdown()
    for rule in report.dropped:
        assert rule in md


def test_load_trips_samples_are_nested_and_seeded(tmp_path, raw_rows):
    cleaned, _ = clean(raw_rows(1000))
    path = tmp_path / "trips.parquet"
    cleaned.to_parquet(path, index=False)

    small = load_trips(100, path=path)
    big = load_trips(500, path=path)
    assert small["id"].tolist() == big["id"].tolist()[:100]
    assert load_trips(100, path=path)["id"].tolist() == small["id"].tolist()
    assert load_trips(100, seed=7, path=path)["id"].tolist() != small["id"].tolist()
    assert len(load_trips(path=path)) == 1000
    with pytest.raises(ValueError):
        load_trips(1001, path=path)


def _zip_bytes(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


@pytest.mark.parametrize("nested", [True, False])
def test_extract_train_csv_from_kaggle_zip(tmp_path, raw_rows, nested):
    csv_bytes = raw_rows(5).to_csv(index=False).encode()
    train_zip = _zip_bytes({"train.csv": csv_bytes})
    if nested:  # "Download All": a zip of zips
        archive = _zip_bytes({"train.zip": train_zip, "test.zip": _zip_bytes({"test.csv": b"x"})})
    else:  # train.zip on its own
        archive = train_zip
    zip_path = tmp_path / "download.zip"
    zip_path.write_bytes(archive)

    out = extract_train_csv(zip_path, tmp_path / "data" / "train.csv")
    assert out.read_bytes() == csv_bytes
    assert sorted(p.name for p in out.parent.iterdir()) == ["train.csv"]


def test_extract_rejects_zip_without_train_csv(tmp_path):
    zip_path = tmp_path / "wrong.zip"
    zip_path.write_bytes(_zip_bytes({"test.csv": b"x"}))
    with pytest.raises(ValueError):
        extract_train_csv(zip_path, tmp_path / "train.csv")


def test_prepare_warns_when_row_count_is_not_kaggles(tmp_path, raw_rows):
    raw = tmp_path / "train.csv"
    raw_rows(20).to_csv(raw, index=False)
    with pytest.warns(UserWarning, match="1,458,644"):
        report = prepare(raw, tmp_path / "c.parquet", tmp_path / "r.json")
    assert report.rows_clean == 20


def test_nrows_run_never_overwrites_the_full_file():
    assert output_paths(None) == (config.CLEAN_PARQUET, config.CLEANING_REPORT_JSON)
    assert output_paths(50_000) == (config.SAMPLE_PARQUET, config.SAMPLE_REPORT_JSON)
    assert output_paths(50_000, "x.parquet", "x.json") == (Path("x.parquet"), Path("x.json"))
