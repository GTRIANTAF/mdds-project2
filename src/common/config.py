"""Shared constants for all tasks: change them here, never in a copy. Task-only constants go in its package."""

from pathlib import Path

# ---------------------------------------------------------------- paths
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_CSV = DATA_DIR / "train.csv"
CLEAN_PARQUET = DATA_DIR / "trips_clean.parquet"
CLEANING_REPORT_JSON = DATA_DIR / "cleaning_report.json"
# `prepare_data --nrows N` writes here, never over the full cleaned file
SAMPLE_PARQUET = DATA_DIR / "trips_clean_sample.parquet"
SAMPLE_REPORT_JSON = DATA_DIR / "cleaning_report_sample.json"
# rows in Kaggle's train.csv; prepare_data warns otherwise
EXPECTED_RAW_ROWS = 1_458_644
RESULTS_DIR = REPO_ROOT / "bench" / "results"
FIGURES_DIR = REPO_ROOT / "report" / "figures"

# ---------------------------------------------------------------- benchmarks
SEED = 42  # sampling the trips (common.data.load_trips)
QUERY_SEED = 43  # generating query workloads (common.workload), independent of SEED
REPEATS = 3  # each timing is the median of this many runs
# from LARGE_N trips on, one run only: a pure-Python build over 1M trips takes minutes
LARGE_N = 500_000
LARGE_N_REPEATS = 1
# None = all rows; samples are nested (the 10k sample is a prefix of the 50k one)
BENCH_SIZES = (10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, None)
SEGMENT_BENCH_SIZES = (1_000, 2_000, 5_000, 10_000, 20_000)
# sizes for `--quick` bench runs
QUICK_BENCH_SIZES = (1_000, 5_000, 10_000)
QUICK_SEGMENT_BENCH_SIZES = (200, 500, 1_000)
# queries timed per batch: one query is too fast to time on its own
QUERIES_PER_BATCH = 200

# ---------------------------------------------------------------- cleaning
# rectangle around the five boroughs (also covers parts of NJ incl. Newark airport); pickup and dropoff must be inside
NYC_BBOX = {
    "lon_min": -74.30,
    "lon_max": -73.65,
    "lat_min": 40.48,
    "lat_max": 40.95,
}
# longer trips are flagged (kept) as duration_outlier; each task says in the report whether it filters them
DURATION_OUTLIER_S = 6 * 3600
# straight-line speed above this is flagged (kept) as speed_outlier: no taxi covers 18 km in 7 s
SPEED_OUTLIER_KMH = 120.0
# drop trips with passenger_count == 0
DROP_ZERO_PASSENGERS = True

# ---------------------------------------------------------------- geometry
UTM_ZONE = 18  # UTM zone 18N (central meridian 75 W) covers New York City
EARTH_RADIUS_KM = 6371.0088  # IUGG mean Earth radius, used by haversine
