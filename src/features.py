"""Feature engineering: lags, rolling statistics, differences, cyclical calendar, missing indicators.
Every temporal feature uses PAST information of the SAME station only (no cross-gap lags, no target leakage)."""
import json
import numpy as np, pandas as pd

from config import (SEED, TARGET, GASES, TEST_START, MODEL_TABLE_CSV, FEATURE_FAMILIES_JSON, RESULTS_DIR)

FAMILIES = {
    "AOD":        ["AOD"],
    "NO2_CO_O3":  ["NO2", "CO", "O3", "NO2_missing", "CO_missing", "O3_missing"],
    "Meteorological": ["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "wind_speed"],
    "Calendar":   ["doy_sin", "doy_cos"],
    "Lag_Rolling": ["pm25_lag1", "pm25_lag1_missing", "pm25_roll3_mean", "pm25_roll7_mean", "pm25_roll7_std",
                    "AOD_lag1", "AOD_diff1", "NO2_lag1", "wind_speed_lag1"],
}
TARGET_HISTORY = ["pm25_lag1", "pm25_lag1_missing", "pm25_roll3_mean", "pm25_roll7_mean", "pm25_roll7_std"]
FEATURES = [c for fam in FAMILIES.values() for c in fam]
META = ["row_id", "date", "id", "sensor_name", "latitude", "longitude", "period"]

DEFINITIONS = {
 "AOD": "aerosol optical depth, day t", "NO2": "Sentinel-5P NO2, day t", "CO": "Sentinel-5P CO, day t", "O3": "Sentinel-5P O3, day t",
 "NO2_missing": "1 if NO2 missing", "CO_missing": "1 if CO missing", "O3_missing": "1 if O3 missing",
 "temperature_celsius": "temperature, day t", "pressure_mb": "pressure, day t", "wind_u": "wind u-component, day t",
 "wind_v": "wind v-component, day t", "wind_speed": "sqrt(u^2+v^2), day t", "doy_sin": "sin(2*pi*day_of_year/365.25)", "doy_cos": "cos(2*pi*day_of_year/365.25)",
 "pm25_lag1": "PM2.5 exactly 1 day earlier (NaN if not observed)", "pm25_lag1_missing": "1 if previous-day PM2.5 not observed",
 "pm25_roll3_mean": "mean PM2.5 over previous 3 days (excl. day t)", "pm25_roll7_mean": "mean PM2.5 over previous 7 days (excl. day t)",
 "pm25_roll7_std": "std PM2.5 over previous 7 days (excl. day t)", "AOD_lag1": "AOD exactly 1 day earlier", "AOD_diff1": "AOD(t) - AOD(t-1)",
 "NO2_lag1": "NO2 exactly 1 day earlier", "wind_speed_lag1": "wind speed exactly 1 day earlier",
}


def exact_lag(d, col, k):
    """Value of `col` for the SAME station exactly k calendar days earlier (NaN if that day was not observed)."""
    tmp = d[["id", "date", col]].copy()
    tmp["date"] = tmp["date"] + pd.Timedelta(days=k)
    out = d[["id", "date"]].merge(tmp.rename(columns={col: "_lag"}), on=["id", "date"], how="left")
    assert len(out) == len(d)
    return out["_lag"].to_numpy()


def past_roll(d, col, window, how):
    """Statistic over the previous `window` calendar days of the same station, EXCLUDING day t (closed='left')."""
    r = d.set_index("date").groupby("id")[col].rolling(window, closed="left", min_periods=2 if how == "std" else 1)
    r = getattr(r, how)()
    assert (r.index.get_level_values("id").to_numpy() == d["id"].to_numpy()).all()
    return r.to_numpy()


def build_features(df):
    """df must contain id, date, pm25, AOD, NO2, CO, O3 and the weather columns (incl. wind_speed)."""
    f = df.sort_values(["id", "date"]).reset_index(drop=True)      # required order for the helpers above
    doy = f["date"].dt.dayofyear
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25); f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    for g in GASES: f[f"{g}_missing"] = f[g].isna().astype(int)          # Sentinel-5P missing indicators
    f["pm25_lag1"]         = exact_lag(f, "pm25", 1)                       # PM2.5 history (past only)
    f["pm25_lag1_missing"] = f["pm25_lag1"].isna().astype(int)
    f["pm25_roll3_mean"]   = past_roll(f, "pm25", "3D", "mean")
    f["pm25_roll7_mean"]   = past_roll(f, "pm25", "7D", "mean")
    f["pm25_roll7_std"]    = past_roll(f, "pm25", "7D", "std")
    f["AOD_lag1"]          = exact_lag(f, "AOD", 1)                        # exogenous lags (lead-lag analysis)
    f["AOD_diff1"]         = f["AOD"] - f["AOD_lag1"]
    f["NO2_lag1"]          = exact_lag(f, "NO2", 1)
    f["wind_speed_lag1"]   = exact_lag(f, "wind_speed", 1)
    return f


def check_no_leakage(f):
    """Leakage tests A-D (lags / rolling windows use only the past of the same station; no forbidden feature)."""
    look = {(i, d): v for i, d, v in zip(f["id"], f["date"], f["pm25"])}
    D = pd.Timedelta(days=1)
    # test A: pm25_lag1 equals the PM2.5 of exactly the previous day, and is NaN exactly when that day is absent
    rows = f[f["pm25_lag1"].notna()].sample(300, random_state=SEED)
    assert all(np.isclose(look[(r.id, r.date - D)], r.pm25_lag1) for r in rows.itertuples())
    rows = f.sample(300, random_state=SEED + 1)
    assert all((np.isnan(r.pm25_lag1)) == ((r.id, r.date - D) not in look) for r in rows.itertuples())

    # test B: rolling stats = manual stat over days t-w .. t-1 (day t excluded)
    def manual(r, w, how):
        v = [look[(r.id, r.date - k * D)] for k in range(1, w + 1) if (r.id, r.date - k * D) in look]
        if how == "mean": return np.mean(v) if len(v) >= 1 else np.nan
        return np.std(v, ddof=1) if len(v) >= 2 else np.nan
    for col, w, how in [("pm25_roll3_mean", 3, "mean"), ("pm25_roll7_mean", 7, "mean"), ("pm25_roll7_std", 7, "std")]:
        for r in f.sample(400, random_state=SEED + 2).itertuples():
            m, got = manual(r, w, how), getattr(r, col)
            assert (np.isnan(m) and np.isnan(got)) or np.isclose(m, got), (col, r.id, r.date, m, got)

    # test C: perturbing day t's OWN PM2.5 must not change ANY feature of that same row
    chk = f[["id", "date", "pm25"]].copy()
    pick = chk.sample(800, random_state=SEED + 3).index
    pset = {(chk.at[i, "id"], chk.at[i, "date"]) for i in pick}
    chk.loc[pick, "pm25"] = chk.loc[pick, "pm25"] * 1000 + 7
    isolated = [i for i in pick if not any((chk.at[i, "id"], chk.at[i, "date"] - k * D) in pset for k in range(1, 8))]
    for name, new in [("pm25_lag1", exact_lag(chk, "pm25", 1)), ("pm25_roll3_mean", past_roll(chk, "pm25", "3D", "mean")),
                      ("pm25_roll7_mean", past_roll(chk, "pm25", "7D", "mean")), ("pm25_roll7_std", past_roll(chk, "pm25", "7D", "std"))]:
        assert np.allclose(f.loc[isolated, name].to_numpy(), pd.Series(new, index=chk.index).loc[isolated].to_numpy(), equal_nan=True), name
    first_rows = f.groupby("id").head(1).index     # the first observation of every station has no past
    assert f.loc[first_rows, ["pm25_lag1", "pm25_roll7_mean"]].isna().all().all()

    # test D: forbidden columns are not features
    assert not set(FEATURES) & {"pm25", "id", "latitude", "longitude", "sensor_name", "date", "period", "row_id"}
    return len(isolated)


def make_model_table(f):
    """Final table (row_id + meta + target + features) used by every model and by the saved folds."""
    f = f.sort_values(["date", "id"]).reset_index(drop=True)
    f.insert(0, "row_id", np.arange(len(f)))
    return f[META + [TARGET] + FEATURES].copy()


def feature_summary(table):
    dev = table[table["period"] == "dev"]
    fs = pd.DataFrame({"feature": FEATURES})
    fs["family"] = [next(k for k, v in FAMILIES.items() if c in v) for c in FEATURES]
    fs["definition"] = fs["feature"].map(DEFINITIONS)
    fs["pct_missing_dev"] = [round(100 * dev[c].isna().mean(), 2) for c in FEATURES]
    fs["mean_dev"] = [dev[c].mean() for c in FEATURES]; fs["std_dev"] = [dev[c].std() for c in FEATURES]
    return fs


def save_model_table(table, table_path=MODEL_TABLE_CSV, info_path=FEATURE_FAMILIES_JSON, summary_path=RESULTS_DIR / "feature_summary.csv"):
    table.to_csv(table_path, index=False)
    with open(info_path, "w") as fh:
        json.dump({"target": TARGET, "features": FEATURES, "families": FAMILIES, "target_history": TARGET_HISTORY,
                   "meta_columns_not_features": META, "test_start": TEST_START, "definitions": DEFINITIONS}, fh, indent=2)
    fs = feature_summary(table)
    fs.to_csv(summary_path, index=False, float_format="%.6g")
    return fs


def features_without(info, *drop_families):
    """Feature list with whole families removed (ablation study), e.g. features_without(info, "AOD")."""
    drop = {c for fam in drop_families for c in info["families"][fam]}
    return [c for c in info["features"] if c not in drop]
