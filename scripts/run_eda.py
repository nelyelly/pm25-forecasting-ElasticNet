"""Exploratory data analysis + time-series diagnostics -> results/Exploratory_Data.csv, results/Exploratory_temporal.csv,
missingness tables and EDA figures.   Usage (from the project root):  python scripts/run_eda.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib; matplotlib.use("Agg")

import eda

df, counts = eda.load_eda_data()
print(f"raw={counts['n_raw']}  <=0: {counts['n_sentinel_low']}  >=500: {counts['n_sentinel_high']}  removed={counts['n_removed_total']}  kept={len(df)}")
print(eda.audit_summary(df, counts))

daily = eda.make_daily(df)
exploratory = eda.build_exploratory_data(df, counts, daily)
eda.save_exploratory_data(exploratory)                                   # results/Exploratory_Data.csv

temporal = eda.build_exploratory_temporal(df, daily)
eda.save_exploratory_temporal(temporal, exploratory)                     # results/Exploratory_temporal.csv

eda.missingness_tables(df)                                               # results/missingness_by_*.csv
eda.eda_figures(df)                                                      # figures/*.png
eda.temporal_figures(daily)                                              # figures/lead_lag.png, acf_pm25.png
print("EDA done: results/ and figures/ updated")
