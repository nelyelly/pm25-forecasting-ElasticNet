# PM2.5 Forecasting - Mediterranean Basin (2016-2026)

Master 1 mini-project (academic year 2026-2027): forecasting **daily surface PM2.5** (µg/m³) from satellite/reanalysis,
air-quality and meteorological data, and comparing models on three dimensions:

1. **Predictive performance** (RMSE primary, MAE, R²),
2. **Robustness** (temporal, spatial and random cross-validation, training-set size),
3. **Explainability stability** (permutation importance, ranking stability across folds/schemes/models).

**Group / assigned model:** ElasticNet (group G2) - Si Ahmed Bouchra Hania, Zaaboub Nelya

> **Project status:** Milestone 1 (data exploration and preprocessing) is complete. Model training, statistical
> testing, ablation and explainability (milestones 2 and 3) are not implemented yet; the corresponding files of the
> template are listed under [Roadmap](#9-roadmap).

---
## 1. Dataset

- **Source:** Kaggle - *Air Quality - Mediterranean Basin (2016-2026)*
  <https://www.kaggle.com/datasets/sarahameziane/air-quality-mediterranean-basin20162026/>
- **Licence:** Kaggle lists "Other (specified in description)". The description states that the raw data come from open platforms (OpenAQ under CC BY 4.0, Copernicus open access, NASA open data) and that the individual source licences must be checked before commercial use. Our use is non-commercial (academic coursework). OpenAQ requires attribution (CC BY 4.0), which is given in the report references.
- **Content:** station PM2.5 joined with Google Earth Engine features: AOD, Sentinel-5P NO2/CO/O3, ERA5 temperature, pressure and wind.
- **Size:** 41,718 rows x 15 columns (combined file), daily, 2016-11-25 to 2026-04-06, 95 station ids (91 sensor names), latitude 36.13-43.53, longitude -5.66-9.14.
- **Target:** `pm25`, continuous, µg/m³ (regression task).
- **Cleaning rule:** rows with PM2.5 missing, <= 0 or >= 500 are removed (735 rows) -> 40,983 rows.
- **Final model table:** 63 stations kept (>= 100 development rows), 36,111 rows, 23 features. The **final test period starts on 2025-01-01** and is never used in any fold.

The data files are **not stored in Git** (see `.gitignore`). Download the dataset and place the CSV files in `data/raw/`:

```
data/raw/combined_gee_pm25.csv      # used by the pipeline
data/raw/pm25.csv                   # source file (audit only)
data/raw/gee_features_daily.csv     # source file (audit only)
```

## 2. Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                  # original CSV files (not versioned)
│   └── processed/            # cleaned_pm25_data.csv, model_table.csv, feature_families.json (not versioned)
├── notebooks/
│   ├── 01_eda.ipynb          # audit, cleaning rule, EDA
│   ├── 02_timeseries.ipynb   # ACF/PACF, stationarity, lead-lag, decision gate
│   └── 03_test_models.ipynb  # quick baselines and outlier-treatment comparison
├── src/
│   ├── config.py             # paths, SEED = 42, project-wide constants
│   ├── preprocessing.py      # cleaning, station selection, leakage-free sklearn pipeline
│   ├── features.py           # lags, rolling statistics, calendar features, leakage tests
│   ├── splits.py             # temporal / spatial / random folds, saved as JSON
│   └── eda.py                # EDA computations used by scripts/run_eda.py and the notebooks
├── scripts/
│   ├── run_preprocessing.py  # raw data -> model_table.csv -> folds
│   └── run_eda.py            # Exploratory_Data.csv, Exploratory_temporal.csv, EDA figures
├── folds/                    # folds_temporal.json, folds_spatial.json, folds_standard.json
├── results/                  # CSV result tables
├── figures/                  # generated figures
├── reports/                  # technical report
└── presentation/             # slides 
```

## 3. Installation

Python 3.14 was used (see `requirements.txt` for exact library versions).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyter                # only needed to open the notebooks
```

`statsmodels` and `ruptures` are required for the ADF / KPSS / Ljung-Box / PACF / regime-break columns of
`Exploratory_temporal.csv`; without them those columns are left empty (a warning is printed).

## 4. How to reproduce Milestone 1

Run the commands **from the project root**, after placing the raw CSV files in `data/raw/`.

```bash
python scripts/run_preprocessing.py   # cleaning, station selection, features, leakage tests, folds, fold checks
python scripts/run_eda.py             # EDA tables and figures
```

Then, optionally, open `notebooks/01_eda.ipynb`, `02_timeseries.ipynb` and `03_test_models.ipynb` in this order and run all cells
(notebooks must stay in `notebooks/` because they use relative paths).

### What each script produces

| Script | Outputs |
|---|---|
| `run_preprocessing.py` | `data/processed/cleaned_pm25_data.csv`, `model_table.csv`, `feature_families.json`; `folds/folds_{temporal,spatial,standard}.json`; `results/stations_kept.csv`, `feature_summary.csv`, `fold_summary.csv`; `figures/dev_test_split.png`, `temporal_folds.png` |
| `run_eda.py` | `results/Exploratory_Data.csv`, `Exploratory_temporal.csv`, `missingness_by_month.csv`, `missingness_by_station.csv`; EDA figures in `figures/` |
| `03_test_models.ipynb` | `results/smoke_test_baseline.csv`, `outlier_treatment_comparison.csv` |

## 5. Methodology (Milestone 1)

- **Cleaning:** remove PM2.5 missing / <= 0 / >= 500 before EDA and splitting; extreme but plausible values are kept (the comparison in `outlier_treatment_comparison.csv` supports this).
- **Station selection** (before splitting): keep stations with >= 100 development records.
- **Features** (23, five families): AOD; NO2/CO/O3 with missing indicators; meteorology (temperature, pressure, wind u/v/speed); calendar (day-of-year sin/cos); lag and rolling features (PM2.5 lag 1 and past-only 3/7-day statistics, AOD lag and difference, NO2 lag, wind-speed lag). All temporal features use **past information of the same station only**, with calendar-exact lags (no lags across gaps).
- **Leakage control:** four automatic tests in `src/features.py` (`check_no_leakage`) run at each preprocessing run; the preprocessing pipeline (median imputation, scaling) is fitted on training folds only.
- **Validation schemes** (5 folds each, fold indices saved once and reused by every model):
  - *Temporal* - `TimeSeriesSplit`, expanding window, 1-date gap (mandatory);
  - *Spatial* - `GroupKFold` grouped by physical site (`sensor_name`); `id` and coordinates are never features (mandatory);
  - *Random* - shuffled `KFold`, **diagnostic only**, never used to select a model.
- **Time-series decision gate:** documented at the end of `notebooks/02_timeseries.ipynb`.

## 6. Key results so far

| Item | Value |
|---|---|
| PM2.5 mean / median / max | 9.46 / 7.85 / 485 µg/m³ |
| Skewness / kurtosis | 17.8 / 651.7 |
| Share above 25 / 50 µg/m³ | 2.98 % / 0.29 % |
| Largest absolute correlation with PM2.5 | NO2 (Pearson 0.16, Spearman 0.25) |
| Highest VIF | 3.1 (no multicollinearity problem) |
| Pooled ACF of PM2.5 at lag 1 / lag 7 | 0.43 / 0.15 |
| Smoke test (temporal CV), RMSE | median 10.48; ElasticNet (alpha = 0.01) 9.49; R² 0.16 |
| Sanity model (shuffled target) | R² about 0 (no leakage detected) |

These baseline numbers only verify the pipeline; the model comparison is part of Milestone 2.

## 7. Reproducibility

- Random seed **42** everywhere (`SEED` in `src/config.py`): folds, bootstrap and models.
- Fold definitions are stored in `folds/*.json` (lists of `row_id` referring to `data/processed/model_table.csv`).
- Library versions are pinned in `requirements.txt`.
- `UNIFY_TWIN_STATIONS` in `src/config.py` (default `False`) controls whether the four sites that appear under two GEE ids are merged into one station. All shipped results use `False`; if you switch it to `True`, re-run both scripts and the notebooks.

## 8. Known limitations

- Only about 47 % of the raw PM2.5 rows have satellite features (the exact-coordinate join keeps rows with an AOD retrieval), so cloudy days are under-represented.
- Observations are irregular: about one third of consecutive observations of a station are more than one day apart; the previous day exists for about 65 % of rows.
- Spikes above 100 µg/m³ are isolated single-station events that cannot be proven real or erroneous.
- Four sites with two ids are not merged by default: they lose data after August 2024 (about 1,400 rows, 3.7 %).
- Station-level ADF/KPSS/Ljung-Box tests exist only for the 17 stations with a long enough consecutive daily segment.

## 9. Roadmap

| Milestone | Deadline | Still to create |
|---|---|---|
| Model training, validation, test, evaluation | 12 Dec 2026 | `src/models.py`, `src/test_evaluation.py`, `scripts/run_training.py`, `scripts/run_evaluation.py`, `results/results.csv`, `hyperparameters.csv`, `experiments.csv`, `figures/robustness_plot.png` |
| Statistical testing and explicability | 2 Jan 2027 | `src/explainability.py`, `src/ablation.py`, `scripts/run_ablation.py`, `scripts/run_explicability.py`, `results/feature_importance.csv`, `comparisons.csv`, `ablation.csv`, `ranking_stability.csv`, `figures/ablation_barplot.png` |
| Final deliverables | - | `reports/technical_report.pdf`, `presentation/slides.pdf` |

## 10. Authors

Zaaboub Nelya, Si Ahmed Bouchra Hania G3
