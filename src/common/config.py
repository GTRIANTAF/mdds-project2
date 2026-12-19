"""Shared constants for all four tasks.

Change a value here, never a copy of it in your own module, so every task
uses the same data, seed and benchmark sizes.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_CSV = DATA_DIR / "train.csv"
CLEAN_PARQUET = DATA_DIR / "trips_clean.parquet"
CLEANING_REPORT_JSON = DATA_DIR / "cleaning_report.json"
# Kaggle's train.csv has exactly this many trips; prepare_data warns otherwise.
EXPECTED_RAW_ROWS = 1_458_644
RESULTS_DIR = REPO_ROOT / "bench" / "results"
FIGURES_DIR = REPO_ROOT / "report" / "figures"

# ---------------------------------------------------------------- benchmarks
SEED = 42
REPEATS = 3  # each timing is the median of this many runs
# None means "all rows". Samples are nested: the 10k sample is the first 10k
# rows of the 50k sample, and so on (see common.data.load_trips).
BENCH_SIZES = (10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, None)
SEGMENT_BENCH_SIZES = (1_000, 2_000, 5_000, 10_000, 20_000)

# ---------------------------------------------------------------- cleaning
# A rectangle around the five boroughs. It is a bounding box, not the city
# boundary, so it also contains parts of New Jersey (including Newark
# airport) and Nassau County. Both pickup and dropoff must lie inside it.
NYC_BBOX = {
    "lon_min": -74.30,
    "lon_max": -73.65,
    "lat_min": 40.48,
    "lat_max": 40.95,
}
# Trips longer than this are kept but flagged in the duration_outlier
# column; each task decides whether to filter them and says so in the report.
DURATION_OUTLIER_S = 6 * 3600
# Trips with passenger_count == 0 are dropped when this is True.
DROP_ZERO_PASSENGERS = True

# ---------------------------------------------------------------- geometry
UTM_ZONE = 18  # UTM zone 18N (central meridian 75 W) covers New York City
EARTH_RADIUS_KM = 6371.0088  # IUGG mean Earth radius, used by haversine
