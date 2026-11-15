"""Cross-validation folds: temporal (TimeSeriesSplit + gap), spatial (GroupKFold by site), random (diagnostic).
Folds are saved ONCE as JSON (row_id lists) and reused by every model."""
import json
import numpy as np, pandas as pd
from sklearn.model_selection import TimeSeriesSplit, GroupKFold, KFold

from config import SEED, TEST_START, MIN_DEV_RECORDS, N_FOLDS, GAP, FOLDS_DIR, RESULTS_DIR, FIGURES_DIR


def make_splits(dev):
    """dev = development rows of the model table (test period excluded). Returns {name: (splits, meta)} where
    splits is a list of (train_positions, val_positions) positional indices into `dev`."""
    dates = np.sort(dev["date"].unique())
    temporal = []                                  # split on unique dates, then map dates -> rows
    for tr_d, va_d in TimeSeriesSplit(n_splits=N_FOLDS, gap=GAP).split(dates):
        temporal.append((np.flatnonzero(dev["date"].isin(pd.Index(dates[tr_d])).to_numpy()),
                         np.flatnonzero(dev["date"].isin(pd.Index(dates[va_d])).to_numpy())))
    try:    gkf = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    except TypeError: gkf = GroupKFold(n_splits=N_FOLDS)       # older scikit-learn: deterministic groups
    # group by physical site (sensor_name): `id`/sensor_name are never features
    spatial = list(gkf.split(dev, groups=dev["sensor_name"]))
    standard = list(KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(dev))   # diagnostic only

    base = {"seed": SEED, "n_folds": N_FOLDS, "test_start": TEST_START, "min_dev_records": MIN_DEV_RECORDS,
            "row_id_refers_to": "model_table.csv"}
    return {
        "temporal": (temporal, {**base, "scheme": "temporal", "gap_observed_dates": GAP, "purpose": "mandatory forecasting evaluation"}),
        "spatial":  (spatial,  {**base, "scheme": "spatial", "groups": "physical site (sensor_name; twin ids merged)", "purpose": "unseen-station generalization"}),
        "standard": (standard, {**base, "scheme": "random_diagnostic", "purpose": "DIAGNOSTIC ONLY - never select a model with it"}),
    }


def pack(dev, splits):
    ids_all = dev["row_id"].to_numpy()
    return [{"fold": k, "train": ids_all[tr].astype(int).tolist(), "val": ids_all[va].astype(int).tolist()}
            for k, (tr, va) in enumerate(splits)]


def save_folds(dev, schemes, out_dir=FOLDS_DIR):
    for name, (splits, meta) in schemes.items():
        with open(out_dir / f"folds_{name}.json", "w") as fh:
            json.dump({**meta, "folds": pack(dev, splits)}, fh)


def load_folds(path):
    with open(path) as fh:
        return json.load(fh)        # {"folds": [{"fold": 0, "train": [row_ids], "val": [row_ids]}, ...]}


def fold_summary(dev, schemes, path=RESULTS_DIR / "fold_summary.csv"):
    rows = []
    for name, (splits, _) in schemes.items():
        for k, (tr, va) in enumerate(splits):
            t, v = dev.iloc[tr], dev.iloc[va]
            rows.append(dict(scheme=name, fold=k, n_train=len(t), n_val=len(v), train_from=t.date.min().date(), train_to=t.date.max().date(),
                             val_from=v.date.min().date(), val_to=v.date.max().date(), n_train_stations=t.id.nunique(), n_val_stations=v.id.nunique(),
                             val_pct_above_25=round(100 * (v.pm25 > 25).mean(), 2)))
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def plot_temporal_folds(dev, temporal_splits, path=FIGURES_DIR / "temporal_folds.png"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 3))
    for k, (tr, va) in enumerate(temporal_splits):
        t, v = dev.iloc[tr], dev.iloc[va]
        ax.barh(k, (t.date.max() - t.date.min()).days, left=t.date.min(), color="C0", height=.5, label="train" if k == 0 else None)
        ax.barh(k, (v.date.max() - v.date.min()).days, left=v.date.min(), color="C1", height=.5, label="validation" if k == 0 else None)
    ax.axvline(pd.Timestamp(TEST_START), c="C3", ls="--", label="final test starts"); ax.set_yticks(range(N_FOLDS)); ax.set_ylabel("fold")
    ax.legend(loc="lower left"); ax.set_title("Temporal CV (expanding window, 1-date gap)")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close(fig)


def plot_dev_test_split(df, path=FIGURES_DIR / "dev_test_split.png"):
    import matplotlib.pyplot as plt
    ax = (df.groupby([df.date.dt.year, "period"]).size().unstack(fill_value=0)
            .plot(kind="bar", stacked=True, figsize=(9, 3.5), color={"dev": "C0", "test": "C3"}))
    ax.set_title("Rows per year: development vs final test"); ax.set_xlabel("year"); ax.set_ylabel("rows")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close(ax.figure)


def check_folds(table, folds_dir=FOLDS_DIR):
    """Sanity checks: no overlap, final test never inside a fold, temporal gap, spatial groups disjoint."""
    dev_ids, test_ids = set(table.loc[table["period"] == "dev", "row_id"]), set(table.loc[table["period"] == "test", "row_id"])
    t = table.set_index("row_id", drop=False)
    assert t.loc[list(dev_ids), "date"].max() < pd.Timestamp(TEST_START) <= t.loc[list(test_ids), "date"].min(), "dev/test overlap in time"
    for name in ("temporal", "spatial", "standard"):
        folds = load_folds(folds_dir / f"folds_{name}.json")["folds"]
        assert len(folds) == N_FOLDS
        seen_val = []
        for fo in folds:
            tr, va = set(fo["train"]), set(fo["val"])
            assert tr.isdisjoint(va), f"{name} fold {fo['fold']}: train/val overlap"
            assert (tr | va) <= dev_ids, f"{name}: row outside development data"
            assert tr.isdisjoint(test_ids) and va.isdisjoint(test_ids), f"{name}: FINAL TEST rows inside a fold"
            T, V = t.loc[list(tr)], t.loc[list(va)]
            if name == "temporal":
                gap_days = (V["date"].min() - T["date"].max()).days
                assert T["date"].max() < V["date"].min() and gap_days >= 2, f"temporal fold {fo['fold']}: no gap (gap={gap_days} d)"
            if name == "spatial":
                assert set(T["id"]).isdisjoint(set(V["id"])), f"spatial fold {fo['fold']}: a station is in both train and validation"
                assert set(T["sensor_name"]).isdisjoint(set(V["sensor_name"])), f"spatial fold {fo['fold']}: a physical site is in both train and validation"
            seen_val += list(va)
        if name in ("spatial", "standard"):
            assert sorted(seen_val) == sorted(dev_ids), f"{name}: validation folds must cover every dev row exactly once"
    return True
