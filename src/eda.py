"""Exploratory analysis: dataset audit, Exploratory_Data.csv, Exploratory_temporal.csv, missingness tables, EDA figures.
Code moved from the former notebook 02 (results are identical)."""
import json, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.linear_model import LinearRegression

from config import SEED, RAW_COMBINED, RESULTS_DIR, FIGURES_DIR, MODEL_ID, MODEL_GROUP, CONTAM, MIN_N, UNIFY_TWIN_STATIONS
import preprocessing as prep

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

VARS = {  # variable: (family, unit, type)
    "pm25": ("Target", "µg/m³", "numeric"),
    "AOD": ("AOD", "dimensionless", "numeric"),
    "NO2": ("NO2", "mol/m² (Sentinel-5P column number density)", "numeric"),
    "CO": ("CO", "mol/m² (Sentinel-5P column number density)", "numeric"),
    "O3": ("O3", "mol/m² (Sentinel-5P column number density)", "numeric"),
    "temperature_celsius": ("Meteorological", "°C", "numeric"),
    "pressure_mb": ("Meteorological", "hPa (mb)", "numeric"),
    "wind_u": ("Meteorological", "m/s", "numeric"),
    "wind_v": ("Meteorological", "m/s", "numeric"),
    "wind_speed": ("Meteorological", "m/s (derived: sqrt(u²+v²))", "numeric"),
    "latitude": ("Spatial", "degrees", "numeric"),
    "longitude": ("Spatial", "degrees", "numeric"),
    "id": ("ID", "-", "id"),
    "date": ("Calendar", "-", "datetime"),
}
NUM = [v for v, m in VARS.items() if m[2] == "numeric"]
PRED = [v for v in NUM if v not in ("pm25",)]
VIF_SET = [v for v in PRED if v != "wind_speed"]          # wind_speed is a function of wind_u/v
SATELLITE = ["NO2", "CO", "O3"]

COLS_DATA = ["model_id","model_group","variable","family","type","unit","n_total","n_missing","pct_missing","n_unique",
 "n_duplicates_key","min","q1","median","q3","max","mean","std","skewness","kurtosis","iqr","n_out_iqr","pct_out_iqr",
 "n_out_z","pct_out_z","n_out_if","pct_out_if","n_out_lof","pct_out_lof","n_sentinel_low","n_sentinel_high",
 "n_removed_total","max_abs_corr","corr_partner","vif","modalities","target_assoc","target_pval","acf_lag1","acf_lag24",
 "pacf_lag1","n_lags_recommended","adf_p","is_leakage_suspect","notes"]
COLS_T = ["model_id", "model_group", "variable", "node_id", "n_records", "t_min", "t_max", "sampling_interval_median_sec",
 "sampling_interval_std_sec", "pct_missing_intervals", "acf_lag1", "acf_lag7", "acf_lag24", "pacf_lag1",
 "ljung_box_p", "adf_p", "kpss_p", "trend_slope_per_day", "trend_pval", "diurnal_amplitude", "seasonal_amplitude",
 "target_drift_stat", "target_drift_pval", "n_days_above_25", "n_days_above_50", "pct_days_above_25", "pct_days_above_50",
 "regime_breaks", "cv_strategy_recommended", "gap_between_train_test_sec", "n_cycles_observed",
 "no2_pct_missing_by_month", "co_pct_missing_by_month", "o3_pct_missing_by_month", "notes"]


# ------------------------------ loading ------------------------------
def load_eda_data(path=RAW_COMBINED):
    """Raw combined file -> cleaned (PM2.5 rule) frame with wind_speed, plus removal counts and the raw shape."""
    raw = prep.load_raw(path)
    df, counts = prep.clean_pm25(raw)
    if UNIFY_TWIN_STATIONS:
        df, _ = prep.unify_station_ids(df)
    df["wind_speed"] = np.hypot(df["wind_u"], df["wind_v"])      # derived from wind_u / wind_v only
    df = df.drop(columns=["datetime_utc"]).sort_values(["id", "date"]).reset_index(drop=True)
    counts["raw_shape"] = raw.shape
    return df, counts


def make_daily(df):
    """Daily regular grid per station (NaN on missing days): exact calendar lags, no cross-gap lags."""
    parts = []
    for sid, g in df.groupby("id"):
        r = g.set_index("date")[NUM].reindex(pd.date_range(g.date.min(), g.date.max(), freq="D"))
        r["id"] = sid; r.index.name = "date"; parts.append(r.reset_index())
    return pd.concat(parts, ignore_index=True)


def lag_corr(daily, var, k):
    x = daily[var] - daily.groupby("id")[var].transform("mean")   # within-station anomaly
    return x.corr(x.groupby(daily["id"]).shift(k))


def audit_summary(df, counts):
    return {"rows_raw": counts["n_raw"], "rows_clean": len(df), "columns": counts["raw_shape"][1],
            "date_min": str(df.date.min().date()), "date_max": str(df.date.max().date()),
            "n_station_ids": df["id"].nunique(), "n_sensor_names": df["sensor_name"].nunique(),
            "lat_range": (round(df.latitude.min(), 3), round(df.latitude.max(), 3)),
            "lon_range": (round(df.longitude.min(), 3), round(df.longitude.max(), 3)),
            "dup_full_rows": int(df.drop(columns="wind_speed").duplicated().sum()),
            "dup_key(date,lat,lon,id)": int(df.duplicated(["date", "latitude", "longitude", "id"]).sum())}


# ------------------------------ Exploratory_Data.csv ------------------------------
def pooled_pacf(daily, max_lag=10):
    """PACF of the target (pooled, within-station) via successive OLS; returns (pacf, 95% band, n leading significant lags)."""
    x = daily["pm25"] - daily.groupby("id")["pm25"].transform("mean")
    L = pd.concat({k: x.groupby(daily["id"]).shift(k) for k in range(0, max_lag + 1)}, axis=1).dropna()
    pacf = []
    for p in range(1, max_lag + 1):
        cols = list(range(1, p + 1))
        pacf.append(LinearRegression(fit_intercept=False).fit(L[cols], L[0]).coef_[-1])
    band = 1.96 / np.sqrt(len(L)); n_lags = 0
    for v in pacf:
        if abs(v) > band: n_lags += 1
        else: break
    return pacf, band, n_lags


def outliers(s):
    s = s.dropna(); v = s.values.reshape(-1, 1)
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    n_iqr = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
    n_z = int((np.abs(stats.zscore(s)) > 3).sum())
    n_if = int((IsolationForest(contamination=CONTAM, random_state=SEED).fit_predict(v) == -1).sum())
    n_lof = int((LocalOutlierFactor(n_neighbors=20, contamination=CONTAM).fit_predict(v) == -1).sum())
    return n_iqr, n_z, n_if, n_lof, iqr


def build_exploratory_data(df, counts, daily):
    pacf, band, n_lags = pooled_pacf(daily)
    Xv = df[VIF_SET].fillna(df[VIF_SET].median())                  # VIF on median-imputed predictors
    Xv = (Xv - Xv.mean()) / Xv.std()
    vif = {c: 1 / (1 - LinearRegression().fit(Xv.drop(columns=c), Xv[c]).score(Xv.drop(columns=c), Xv[c])) for c in VIF_SET}
    pear = df[NUM].corr()
    rows = []
    for var, (fam, unit, typ) in VARS.items():
        s = df[var]; n = len(s)
        r = dict(model_id=MODEL_ID, model_group=MODEL_GROUP, variable=var, family=fam, type=typ, unit=unit,
                 n_total=n, n_missing=int(s.isna().sum()), pct_missing=round(100 * s.isna().mean(), 3),
                 n_unique=int(s.nunique()), n_duplicates_key=int(df.duplicated(["date", "latitude", "longitude", "id"]).sum()))
        if typ == "numeric":
            n_iqr, n_z, n_if, n_lof, iqr = outliers(s); nn = s.notna().sum()
            others = pear[var].drop(var).abs()
            if var == "pm25": assoc, pval = "-", np.nan
            else:
                m = df[[var, "pm25"]].dropna()
                rho, pval = stats.spearmanr(m[var], m["pm25"])
                assoc = f"pearson_r={m[var].corr(m['pm25']):.3f}; spearman={rho:.3f}"
            r.update(min=s.min(), q1=s.quantile(.25), median=s.median(), q3=s.quantile(.75), max=s.max(),
                     mean=s.mean(), std=s.std(), skewness=s.skew(), kurtosis=s.kurt(), iqr=iqr,
                     n_out_iqr=n_iqr, pct_out_iqr=100 * n_iqr / nn, n_out_z=n_z, pct_out_z=100 * n_z / nn,
                     n_out_if=n_if, pct_out_if=100 * n_if / nn, n_out_lof=n_lof, pct_out_lof=100 * n_lof / nn,
                     max_abs_corr=others.max(), corr_partner=others.idxmax(), vif=vif.get(var, np.nan),
                     target_assoc=assoc, target_pval=pval,
                     acf_lag1=lag_corr(daily, var, 1) if var not in ("latitude", "longitude") else np.nan,
                     acf_lag24=np.nan)          # daily data: lag-24 (diurnal) not applicable
            r["pacf_lag1"] = r["acf_lag1"]
            if var == "pm25": r["n_lags_recommended"] = n_lags
        else:
            r.update(corr_partner="")
        r.update(n_sentinel_low=counts["n_sentinel_low"] if var == "pm25" else np.nan,
                 n_sentinel_high=counts["n_sentinel_high"] if var == "pm25" else np.nan,
                 n_removed_total=counts["n_removed_total"], is_leakage_suspect=False)
        notes = []
        if typ == "numeric" and abs(r.get("skewness", 0)) > 2: notes.append("highly skewed")
        if typ == "numeric" and r.get("max_abs_corr", 0) > 0.9: notes.append(f"|r|>0.9 with {r['corr_partner']}")
        if typ == "numeric" and r.get("vif", 0) > 10: notes.append("VIF>10")
        if var in ("NO2", "CO", "O3"): notes.append("Sentinel-5P: median impute + missing indicator in train folds only")
        if var in ("latitude", "longitude", "id"): notes.append("NOT a predictive feature in spatial CV")
        r["notes"] = "; ".join(notes)
        rows.append(r)
    eda = pd.DataFrame(rows)
    eda.loc[eda.variable == "id", "modalities"] = df["id"].nunique()
    return eda.reindex(columns=COLS_DATA)


def save_exploratory_data(eda, out_dir=RESULTS_DIR):
    eda.to_csv(f"{out_dir}/Exploratory_Data.csv", index=False, encoding="utf-8", float_format="%.6g")


# ------------------------------ Exploratory_temporal.csv ------------------------------
def build_exploratory_temporal(df, daily):
    try:
        from statsmodels.tsa.stattools import adfuller, kpss, pacf
        from statsmodels.stats.diagnostic import acorr_ljungbox
        has_sm = True
    except ImportError:
        has_sm = False
        print("statsmodels missing -> ADF / KPSS / Ljung-Box / PACF left empty (pip install statsmodels)")
    try:
        import ruptures as rpt
        has_rpt = True
    except ImportError:
        has_rpt = False
        print("ruptures missing -> regime_breaks left empty (pip install ruptures)")

    trows = []
    for sid, g in df.groupby("id"):
        g = g.sort_values("date")
        s = daily.loc[daily.id == sid].set_index("date")["pm25"]
        obs = s.dropna(); n = len(obs); span = len(s)
        if len(obs) > 0:                                   # longest segment of consecutive daily observations
            segment_id = obs.index.to_series().diff().dt.days.gt(1).cumsum()
            segments = obs.groupby(segment_id)
            obs_contig = segments.get_group(segments.size().idxmax())
        else:
            obs_contig = obs
        dt = g.date.diff().dt.total_seconds().dropna()
        r = dict(model_id=MODEL_ID, model_group=MODEL_GROUP, variable="pm25", node_id=str(sid), n_records=n,
                 t_min=g.date.min().date(), t_max=g.date.max().date(),
                 sampling_interval_median_sec=dt.median() if len(dt) else np.nan,
                 sampling_interval_std_sec=dt.std() if len(dt) > 1 else np.nan,
                 pct_missing_intervals=round(100 * (1 - n / span), 2))
        ok = n >= MIN_N
        r["acf_lag1"] = s.corr(s.shift(1)) if ok else np.nan
        r["acf_lag7"] = s.corr(s.shift(7)) if ok else np.nan
        r["acf_lag24"] = s.corr(s.shift(24)) if ok else np.nan
        r["pacf_lag1"] = np.nan; r["ljung_box_p"] = np.nan; r["adf_p"] = np.nan; r["kpss_p"] = np.nan
        if has_sm and len(obs_contig) >= MIN_N:            # tests on the longest consecutive daily segment
            try: r["ljung_box_p"] = float(acorr_ljungbox(obs_contig.values, lags=[10])["lb_pvalue"].iloc[0])
            except Exception: pass
            try: r["adf_p"] = adfuller(obs_contig.values, autolag="AIC")[1]
            except Exception: pass
            try: r["kpss_p"] = kpss(obs_contig.values, regression="c", nlags="auto")[1]
            except Exception: pass
            try: r["pacf_lag1"] = pacf(obs_contig.values, nlags=1, method="ywm")[1]
            except Exception: pass
        if ok:
            lr = stats.linregress((g.date - g.date.min()).dt.days.values, g.pm25.values)
            r["trend_slope_per_day"] = lr.slope; r["trend_pval"] = lr.pvalue
            half = n // 2                                   # first half vs second half (chronological)
            ks = stats.ks_2samp(g.pm25.values[:half], g.pm25.values[half:])
            r["target_drift_stat"] = ks.statistic; r["target_drift_pval"] = ks.pvalue
            mon = g.groupby(g.date.dt.month).pm25.mean()
            r["seasonal_amplitude"] = mon.max() - mon.min() if len(mon) >= 6 else np.nan
        r["diurnal_amplitude"] = np.nan                     # daily data
        r["n_days_above_25"] = int((g.pm25 > 25).sum()); r["n_days_above_50"] = int((g.pm25 > 50).sum())
        r["pct_days_above_25"] = round(100 * r["n_days_above_25"] / n, 2)
        r["pct_days_above_50"] = round(100 * r["n_days_above_50"] / n, 2)
        r["regime_breaks"] = np.nan
        if has_rpt and len(obs_contig) >= MIN_N:
            r["regime_breaks"] = len(rpt.Pelt(model="rbf").fit(obs_contig.values.reshape(-1, 1)).predict(pen=10)) - 1
        r["cv_strategy_recommended"] = "temporal" if ok else "spatial"
        r["gap_between_train_test_sec"] = 86400.0
        r["n_cycles_observed"] = round((g.date.max() - g.date.min()).days / 365.25, 2)
        for v in SATELLITE:                                 # monthly satellite missingness by station
            r[f"{v.lower()}_pct_missing_by_month"] = json.dumps(
                g.groupby(g.date.dt.to_period("M").astype(str))[v].apply(lambda x: round(100 * x.isna().mean(), 1)).to_dict())
        notes = []
        if n < MIN_N: notes.append(f"<{MIN_N} records: exclude from temporal diagnostics")
        if r["pct_missing_intervals"] > 50: notes.append("many missing calendar days: lags only on consecutive days")
        if len(obs_contig) < MIN_N: notes.append("no sufficiently long consecutive segment for time-series tests")
        r["notes"] = "; ".join(notes)
        trows.append(r)
    return pd.DataFrame(trows).reindex(columns=COLS_T)


def save_exploratory_temporal(temporal, eda, out_dir=RESULTS_DIR):
    temporal.to_csv(f"{out_dir}/Exploratory_temporal.csv", index=False, encoding="utf-8", float_format="%.6g")
    if temporal.adf_p.notna().any():                        # propagate median station ADF p-value to Exploratory_Data.csv
        eda.loc[eda.variable == "pm25", "adf_p"] = temporal.adf_p.median()
        save_exploratory_data(eda, out_dir)


# ------------------------------ missingness tables ------------------------------
def missingness_tables(df, out_dir=RESULTS_DIR):
    station_missing = (df.groupby("id").agg(total_records=("pm25", "size"), first_date=("date", "min"), last_date=("date", "max")).reset_index())
    for col in SATELLITE:
        counts = df.groupby("id")[col].apply(lambda x: x.isna().sum()).rename(f"{col}_missing")
        station_missing = station_missing.merge(counts, on="id")
        station_missing[f"{col}_missing_pct"] = station_missing[f"{col}_missing"] / station_missing["total_records"] * 100
    station_missing.to_csv(f"{out_dir}/missingness_by_station.csv", index=False)
    monthly = df.copy(); monthly["calendar_month"] = monthly["date"].dt.to_period("M").astype(str)
    monthly_missing = monthly.groupby("calendar_month")[SATELLITE].agg(lambda x: x.isna().mean() * 100).reset_index()
    monthly_missing.to_csv(f"{out_dir}/missingness_by_month.csv", index=False)
    return station_missing, monthly_missing


# ------------------------------ figures ------------------------------
def _save(name, fig_dir):
    plt.tight_layout(); plt.savefig(f"{fig_dir}/{name}.png", dpi=130); plt.close()


def eda_figures(df, fig_dir=FIGURES_DIR):
    pear, spear = df[NUM].corr(), df[NUM].corr(method="spearman")
    # target: raw scale + log scale, with 25 / 50 µg/m³ thresholds
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    sns.histplot(df.pm25, bins=80, ax=ax[0]); ax[0].set_title("PM2.5 (µg/m³)")
    sns.histplot(np.log1p(df.pm25), bins=60, ax=ax[1], color="C1"); ax[1].set_title("log1p(PM2.5)")
    sns.boxplot(x=df.pm25, ax=ax[2]); ax[2].set_title("PM2.5 boxplot")
    for a in (ax[0], ax[2]): a.axvline(25, c="orange", ls="--"); a.axvline(50, c="red", ls="--")
    _save("pm25_distribution", fig_dir)
    # predictors: histogram + boxplot
    for grp, name in [(["AOD","NO2","CO","O3"], "satellite"), (["temperature_celsius","pressure_mb","wind_speed","wind_u"], "meteo")]:
        fig, ax = plt.subplots(2, 4, figsize=(16, 6))
        for i, c in enumerate(grp):
            sns.histplot(df[c].dropna(), bins=50, ax=ax[0, i]); ax[0, i].set_title(c)
            sns.boxplot(x=df[c].dropna(), ax=ax[1, i])
        _save(f"predictors_{name}", fig_dir)
    # Sentinel-5P missingness by month
    ms = df.assign(month=df.date.dt.to_period("M").astype(str))[["month","NO2","CO","O3"]]
    mm = ms.groupby("month")[["NO2","CO","O3"]].apply(lambda g: g.isna().mean() * 100)
    fig, ax = plt.subplots(figsize=(14, 3.5)); mm.plot(ax=ax); ax.set_ylabel("% missing"); ax.set_title("Sentinel-5P missingness by month")
    _save("missing_by_month", fig_dir)
    # correlation heatmaps
    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(pear.loc[NUM, NUM], annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax[0], cbar=False); ax[0].set_title("Pearson")
    sns.heatmap(spear.loc[NUM, NUM], annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax[1], cbar=False); ax[1].set_title("Spearman")
    _save("correlation_matrix", fig_dir)
    # seasonality: month, year and station-level differences
    d = df.copy(); d["month"] = d.date.dt.month; d["year"] = d.date.dt.year
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    sns.boxplot(data=d, x="month", y="pm25", showfliers=False, ax=ax[0]); ax[0].set_title("PM2.5 by month")
    sns.boxplot(data=d, x="year", y="pm25", showfliers=False, ax=ax[1]); ax[1].set_title("PM2.5 by year")
    st = d.groupby("id").pm25.median().sort_values(); ax[2].plot(st.values); ax[2].set_title("Median PM2.5 per station (sorted)")
    _save("seasonality_station", fig_dir)
    # PM2.5-AOD relationship, split by meteorology (wind speed terciles)
    d = df.dropna(subset=["AOD"]).copy(); d = d[d.AOD < d.AOD.quantile(.995)]
    d["wind_bin"] = pd.qcut(d.wind_speed, 3, labels=["low wind", "mid wind", "high wind"])
    g = sns.lmplot(data=d.sample(min(len(d), 8000), random_state=SEED), x="AOD", y="pm25", col="wind_bin",
                   scatter_kws=dict(s=5, alpha=.3), line_kws=dict(color="red"), height=4)
    g.savefig(f"{fig_dir}/aod_pm25_by_wind.png", dpi=130); plt.close("all")
    histogrammes_figure(df, fig_dir); station_counts_figure(df, fig_dir)


def histogrammes_figure(df, fig_dir=FIGURES_DIR):
    """Histograms of the three key variables: PM2.5, AOD and temperature (figures/eda_histogrammes.png)."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, (c, lab) in zip(ax, [("pm25", "PM2.5 (µg/m³)"), ("AOD", "AOD (dimensionless)"), ("temperature_celsius", "Temperature (°C)")]):
        sns.histplot(df[c].dropna(), bins=50, kde=True, ax=a); a.set_title(f"Distribution of {lab}"); a.set_xlabel(lab)
    ax[0].axvline(25, c="orange", ls="--", label="25 µg/m³"); ax[0].axvline(50, c="red", ls="--", label="50 µg/m³"); ax[0].legend()
    _save("eda_histogrammes", fig_dir)


def station_counts_figure(df, fig_dir=FIGURES_DIR):
    """Categorical plots: observations per station (sorted) and per year (figures/stations_observations.png)."""
    fig, ax = plt.subplots(1, 2, figsize=(15, 4))
    cnt = df.groupby("id").size().sort_values(ascending=False)
    ax[0].bar(range(len(cnt)), cnt.values); ax[0].axhline(100, c="red", ls="--", label="100 records")
    ax[0].set_xlabel(f"station id (ranked, {len(cnt)} ids)"); ax[0].set_ylabel("observations"); ax[0].set_title("Observations per station"); ax[0].legend()
    yr = df.groupby(df.date.dt.year).agg(observations=("id", "size"), stations=("id", "nunique"))
    ax[1].bar(yr.index.astype(str), yr["observations"]); ax[1].set_title("Observations per year (label = active stations)")
    for i, (o, n) in enumerate(zip(yr["observations"], yr["stations"])): ax[1].text(i, o, str(n), ha="center", va="bottom", fontsize=8)
    ax[1].set_xlabel("year"); ax[1].set_ylabel("observations")
    _save("stations_observations", fig_dir)


def pacf_figure(pacf, band, fig_dir=FIGURES_DIR):
    """Pooled within-station PACF of PM2.5, lags 1-10, with the 95% band (figures/pacf_pm25.png)."""
    plt.figure(figsize=(7, 3)); plt.bar(range(1, len(pacf) + 1), pacf); plt.axhline(0, c="k")
    plt.axhline(band, c="r", ls="--"); plt.axhline(-band, c="r", ls="--")
    plt.title("Pooled PACF PM2.5 (consecutive-day stretches, 95% band)"); plt.xlabel("Lag (days)"); plt.ylabel("Partial autocorrelation")
    _save("pacf_pm25", fig_dir)


def lead_lag_table(daily, max_lag=7):
    """corr(PM2.5_t, X_(t-k)) on within-station anomalies, calendar-exact daily lags."""
    ds = daily.sort_values(["id", "date"]).copy()
    pm = ds["pm25"] - ds.groupby("id")["pm25"].transform("mean")
    res = {}
    for v in ["AOD", "NO2", "CO", "O3", "wind_speed", "temperature_celsius", "pressure_mb"]:
        x = ds[v] - ds.groupby("id")[v].transform("mean")
        res[v] = [pm.corr(x.groupby(ds["id"]).shift(k)) for k in range(0, max_lag + 1)]
    return pd.DataFrame(res, index=[f"lag {k}" for k in range(0, max_lag + 1)])


def temporal_figures(daily, fig_dir=FIGURES_DIR):
    ll = lead_lag_table(daily)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(ll.T, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax); ax.set_title("corr(PM2.5_t, X_{t-k}) (within-station)")
    _save("lead_lag", fig_dir)
    acf = [lag_corr(daily, "pm25", k) for k in range(1, 15)]
    plt.figure(figsize=(7, 3)); plt.bar(range(1, 15), acf); plt.axhline(0, c="k")
    plt.title("Pooled ACF PM2.5"); plt.xlabel("Lag (days)"); plt.ylabel("Autocorrelation")
    _save("acf_pm25", fig_dir)
    pacf, band, _ = pooled_pacf(daily)
    pacf_figure(pacf, band, fig_dir)
    return ll, acf
