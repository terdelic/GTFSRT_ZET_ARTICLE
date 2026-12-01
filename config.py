"""
config.py -- all settings of the project in one place.

Paths, analysed days, train/validation/test split, sample sizes, and model
parameters are defined here. All other scripts read their values from this file.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# 1) PATHS
# ---------------------------------------------------------------------------
# Project root = folder that contains this file.
ROOT = Path(__file__).resolve().parent

# Input data (folder data/):
DATA_DIR = ROOT / "data"
HISTORY_CSV = DATA_DIR / "ZET_History.csv"                      # export of the TripHistory table
if not HISTORY_CSV.exists() and HISTORY_CSV.with_suffix(".zip").exists():
    HISTORY_CSV = HISTORY_CSV.with_suffix(".zip")               # the CSV can also be stored zipped

# Static GTFS: all other ZIP files in the data/ folder are treated as versions of the
# static GTFS feed (they do not have to be extracted). ZET publishes a new version
# every few weeks, and the trips in a new version receive new identifiers
# (e.g., 0_1_... -> 0_11_...). Script 01 selects, for EACH DAY, the version that
# contains the trips of that day (selection result: table results/tables/Q_gtfs_versions).
GTFS_ZIPS = sorted(p for p in DATA_DIR.glob("*.zip") if p.stem != "ZET_History")
GTFS_FEED_FOR_DATE = {}       # manual selection (otherwise automatic), e.g. {"20260112": "tld-1071-202601090015"}
MIN_FEED_MATCH_PCT = 90       # a day is analysed only if the selected version contains >= 90 % of its trips

# Intermediate results (parquet files) saved between the steps.
WORK_DIR = ROOT / "work"

# Final results.
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"      # CSV + LaTeX tables
FIGURES_DIR = RESULTS_DIR / "figures"    # PNG + PDF figures

# ---------------------------------------------------------------------------
# 2) TIME ZONE AND DAYS
# ---------------------------------------------------------------------------
TIMEZONE = "Europe/Zagreb"

# Days (startDate from GTFS-RT, i.e., the service date) included in the analysis.
ANALYSIS_DATES = [
    "20251222", "20251223", "20251224",          # week before Christmas (school holidays)
    "20260112", "20260113", "20260114", "20260115", "20260116",
]
HOLIDAY_PERIOD_DATES = {"20251222", "20251223", "20251224"}

# Split into sets (chronological, days are not mixed between the sets):
VAL_DATE = "20260115"     # validation: early stopping + interval calibration
TEST_DATE = "20260116"    # test: all reported prediction results are computed on this day
# All other days in ANALYSIS_DATES form the training set.

# Fallback: if a tripId is not found in the selected version, try to link it
# through the part after the service identifier (<block>_<route>_<n>) WITHIN that
# version. With the correct GTFS versions this is not needed (all trips are linked directly).
ALLOW_SUFFIX_TRIP_MATCH = True

# ---------------------------------------------------------------------------
# 3) CLEANING AND MAP MATCHING
# ---------------------------------------------------------------------------
MAX_ABS_DELAY_S = 3 * 3600    # |delay| larger than this (3 h) -> NaN
DELAY_SENTINELS = [32767, -32768]   # "no data" markers (int16), always -> NaN
TRIP_WINDOW_S = 3 * 3600      # records outside the scheduled trip duration +- 3 h are removed
STOP_MATCH_MAX_DIST_M = 80    # stop farther than 80 m from the route -> reported in the quality table
MAX_OFF_ROUTE_M = 100         # vehicle farther than 100 m from the route -> record is removed
BACKWARD_TOL_M = 30           # tolerated backward movement along the route due to GPS noise
MAX_SPEED_MS = 25.0           # 90 km/h -- upper speed limit used in map matching
SEARCH_MARGIN_M = 100         # additional search margin ahead of the previous position
MIN_POINTS_PER_TRIP = 10      # trips with fewer than 10 matched records are removed
STOP_ARRIVAL_BUFFER_M = 30    # arrival = moment when the vehicle passes the point 30 m BEFORE the stop
                              # (so that the arrival, and not the departure after the dwell time, is measured)
MAX_GAP_FOR_PASSAGE_S = 180   # an arrival is accepted only if the neighbouring records are <= 180 s apart
MIN_DIST_FROM_FIRST_STOP_M = 20   # records before the departure from the first stop are not used for samples

# ---------------------------------------------------------------------------
# 4) DATASET FOR MACHINE LEARNING
# ---------------------------------------------------------------------------
OBS_SAMPLE_FRAC = 0.30        # share of vehicle records used for the machine learning samples
MAX_STOPS_AHEAD = 10          # arrivals are predicted for at most 10 downstream stops
MAX_HORIZON_S = 3600          # ... and at most 60 min ahead
SPEED_WINDOW_S = 60           # window for the current speed of the vehicle
LEADER_MAX_AGE_S = 3600       # the arrival of the preceding vehicle can be at most 60 min old

# Classes of the prediction horizon (seconds) for tables and figures.
HORIZON_BINS_S = [0, 120, 300, 600, 1200, 3600]
HORIZON_LABELS = ["0-2", "2-5", "5-10", "10-20", "20-60"]

# ---------------------------------------------------------------------------
# 5) HISTORICAL BASELINES M2/M3 (estimator of the application)
# ---------------------------------------------------------------------------
TRIM_LOW, TRIM_HIGH = 0.20, 0.80      # trimming at 20 % / 80 % as in the application
TIME_WINDOWS_MIN = [30, 10]           # M3: same query, but only history within +-30 / +-10 min
M3_EVAL_ROWS = 100_000                # M3 is computationally expensive -- evaluated on a random test subset

# ---------------------------------------------------------------------------
# 6) MODELS
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
MAX_TRAIN_ROWS = None         # upper limit of training rows (None = all training samples)
MLP_TRAIN_ROWS = 300_000      # the optional MLP is trained on a smaller sample

LGB_PARAMS = dict(
    objective="l1",            # minimises the absolute error (MAE), robust to outliers
    learning_rate=0.05,
    num_leaves=255,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbose=-1,
)
LGB_MAX_ROUNDS = 3000
LGB_EARLY_STOP = 100

XGB_PARAMS = dict(
    objective="reg:absoluteerror",
    learning_rate=0.05,
    max_depth=10,
    min_child_weight=50,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    max_cat_to_onehot=1,
)
XGB_MAX_ROUNDS = 3000
XGB_EARLY_STOP = 100

INTERVAL_ALPHA = 0.20         # 80 % prediction interval (quantiles 0.1 and 0.9)
QUANTILE_MAX_ROUNDS = 1500    # quantile LightGBM models (lower/upper interval bound)

MLP_HIDDEN = (128, 64)        # two hidden layers of the optional neural network
MLP_MAX_ITER = 60             # at most 60 epochs (with early stopping)

RUN_XGBOOST = True            # False -> skip XGBoost
RUN_MLP = False               # True -> also train the optional neural network (MLP)
RUN_ABLATION = True           # additional LightGBM models without individual feature groups
SHAP_ROWS = 3_000             # number of test rows for the SHAP analysis

N_JOBS = -1                   # number of CPU cores (-1 = all)
