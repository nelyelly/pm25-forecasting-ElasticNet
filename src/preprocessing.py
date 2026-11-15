"""Cleaning, station selection and the leakage-free sklearn preprocessing pipeline."""
import json
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import ElasticNet
from sklearn.compose import TransformedTargetRegressor

from config import (SEED, TARGET, TEST_START, MIN_DEV_RECORDS, RAW_COMBINED, CLEANED_CSV,
                    MODEL_TABLE_CSV, FEATURE_FAMILIES_JSON, RESULTS_DIR)


# ------------------------------ loading / cleaning ------------------------------
def load_raw(path=RAW_COMBINED):
    return pd.read_csv(path, parse_dates=["date"])


def clean_pm25(raw):
    """Remove rows with missing PM2.5, PM2.5 <= 0 or PM2.5 >= 500 (before EDA and splitting).
    Returns the cleaned frame and the removal counts."""
    counts = dict(n_raw=len(raw),
                  n_missing_target=int(raw[TARGET].isna().sum()),
                  n_sentinel_low=int((raw[TARGET] <= 0).sum()),
                  n_sentinel_high=int((raw[TARGET] >= 500).sum()))
    df = raw[raw[TARGET].notna() & (raw[TARGET] > 0) & (raw[TARGET] < 500)].copy()
    counts["n_removed_total"] = counts["n_raw"] - len(df)
    return df, counts


def unify_station_ids(df):
    """One physical station = one id. Four sites appear under two GEE ids (about 100 m apart, the old id stops
    where the new one starts). Keep the smaller id as station key `id`, store the original in `gee_id`, and drop
    the rows duplicated on (station, date). Returns (frame, number of duplicate rows removed)."""
    df = df.copy()
    df["gee_id"] = df["id"]
    n_ids = df.groupby("sensor_name")["id"].transform("nunique")
    df.loc[n_ids > 1, "id"] = df[n_ids > 1].groupby("sensor_name")["id"].transform("min")
    n_before = len(df)
    df = df.sort_values(["id", "date", "gee_id"]).drop_duplicates(["id", "date"], keep="first")
    df = df.sort_values(["date", "gee_id"]).reset_index(drop=True)
    return df, n_before - len(df)


def prepare_cleaned(df):
    """Cleaned data -> modelling frame: drop datetime_utc, add wind_speed (from wind_u / wind_v only), sort."""
    df = df.drop(columns=["datetime_utc"]).sort_values(["id", "date"]).reset_index(drop=True)
    df["wind_speed"] = np.hypot(df["wind_u"], df["wind_v"])
    assert df[TARGET].between(0, 500, inclusive="neither").all(), "invalid PM2.5 still present"
    assert not df.duplicated(["id", "date"]).any(), "duplicate (id, date)"
    return df


def load_cleaned(path=CLEANED_CSV):
    return prepare_cleaned(pd.read_csv(path, parse_dates=["date"]))


# ------------------------------ development / test period + station selection ------------------------------
def select_stations(df, test_start=TEST_START, min_dev_records=MIN_DEV_RECORDS, save=True):
    """Tag rows dev/test, keep stations with >= min_dev_records development rows (decided before splitting)."""
    df = df.copy()
    df["period"] = np.where(df["date"] < pd.Timestamp(test_start), "dev", "test")
    cnt = (df.pivot_table(index="id", columns="period", values=TARGET, aggfunc="size", fill_value=0)
             .reindex(columns=["dev", "test"], fill_value=0))
    cnt["kept"] = cnt["dev"] >= min_dev_records
    stations_kept = cnt.reset_index()
    if save:
        stations_kept.to_csv(RESULTS_DIR / "stations_kept.csv", index=False)
    return df[df["id"].isin(cnt.index[cnt["kept"]])].copy(), stations_kept


# ------------------------------ leakage-free sklearn pipeline ------------------------------
def build_pipeline(alpha=1.0, l1_ratio=0.5, scaler="standard", log_target=False, seed=SEED, max_iter=1000):
    """Median imputation -> scaling -> ElasticNet. Call .fit() on a TRAINING fold only (no leakage)."""
    scaler_obj = StandardScaler() if scaler == "standard" else RobustScaler()
    pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", scaler_obj),
                     ("model", ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=max_iter, random_state=seed))])
    if log_target:   # train on log1p(y); predictions come back on the original ug/m3 scale
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def load_model_table(path=MODEL_TABLE_CSV):
    t = pd.read_csv(path, parse_dates=["date"])
    return t.set_index("row_id", drop=False)      # index = row_id, so folds can use .loc[ids]


def load_feature_info(path=FEATURE_FAMILIES_JSON):
    with open(path) as fh:
        return json.load(fh)
