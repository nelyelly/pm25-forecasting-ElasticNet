"""Project-wide settings: paths, random seed and the shared experimental choices."""
from pathlib import Path

# ------------------------------ paths (relative to the project root) ------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = ROOT / "data" / "raw"
DATA_PROC_DIR = ROOT / "data" / "processed"
FOLDS_DIR = ROOT / "folds"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

RAW_COMBINED = DATA_RAW_DIR / "combined_gee_pm25.csv"      # PM2.5 stations + GEE features (used)
RAW_PM25 = DATA_RAW_DIR / "pm25.csv"                       # source file: station PM2.5
RAW_GEE = DATA_RAW_DIR / "gee_features_daily.csv"          # source file: GEE features
CLEANED_CSV = DATA_PROC_DIR / "cleaned_pm25_data.csv"
MODEL_TABLE_CSV = DATA_PROC_DIR / "model_table.csv"
FEATURE_FAMILIES_JSON = DATA_PROC_DIR / "feature_families.json"

# ------------------------------ project-wide choices ------------------------------
SEED = 42
TARGET = "pm25"
GASES = ["NO2", "CO", "O3"]
PM25_MIN_EXCLUSIVE, PM25_MAX_EXCLUSIVE = 0, 500   # valid range is 0 < PM2.5 < 500
TEST_START = "2025-01-01"   # everything on/after this date = FINAL TEST period, never used for CV / tuning
MIN_DEV_RECORDS = 100       # keep a station only if it has >= this many DEVELOPMENT-period records
N_FOLDS = 5
GAP = 1                     # temporal CV: skip 1 observed date between train and validation
# Four physical sites appear under two GEE ids. False = results shipped in this repo (ids kept as in the raw file);
# True = merge twin ids into one station (see preprocessing.unify_station_ids) and regenerate everything.
UNIFY_TWIN_STATIONS = False

# ------------------------------ EDA settings ------------------------------
MODEL_ID, MODEL_GROUP = "elasticnet_pm25", "G2"
CONTAM = 0.02               # assumed contamination for IsolationForest / LOF
MIN_N = 30                  # minimum records for station-level time-series diagnostics

for _d in (DATA_RAW_DIR, DATA_PROC_DIR, FOLDS_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)
