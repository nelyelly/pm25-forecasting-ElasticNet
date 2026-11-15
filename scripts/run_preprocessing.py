"""Raw data -> cleaned data -> station selection -> features -> model table -> saved CV folds.
Usage (from the project root):  python scripts/run_preprocessing.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib; matplotlib.use("Agg")

from config import CLEANED_CSV, FOLDS_DIR, UNIFY_TWIN_STATIONS
import preprocessing as prep, features as feat, splits as spl

raw = prep.load_raw()
df, counts = prep.clean_pm25(raw)                                   # PM2.5 missing / <=0 / >=500 removed
print(counts)
if UNIFY_TWIN_STATIONS:                                             # one physical station = one id (optional)
    df, n_dup = prep.unify_station_ids(df)
    print(f"{df.gee_id.nunique()} GEE ids -> {df.id.nunique()} stations | duplicate (station, date) rows removed: {n_dup}")
df.to_csv(CLEANED_CSV, index=False)

df = prep.prepare_cleaned(df)
df, stations_kept = prep.select_stations(df)                        # dev/test period + station filter
print(f"stations kept: {int(stations_kept.kept.sum())} of {len(stations_kept)} | rows: {len(df):,}")
spl.plot_dev_test_split(df)

f = feat.build_features(df)
print("leakage tests passed on", feat.check_no_leakage(f), "isolated perturbed rows")
table = feat.make_model_table(f)
feat.save_model_table(table)
print(f"model_table: {table.shape[0]:,} rows x {table.shape[1]} columns")

dev = table[table["period"] == "dev"].copy()
schemes = spl.make_splits(dev)
spl.save_folds(dev, schemes)
spl.fold_summary(dev, schemes)
spl.plot_temporal_folds(dev, schemes["temporal"][0])
spl.check_folds(table)
print("All fold checks passed - the final test period is not in any fold. Folds saved in", FOLDS_DIR)
