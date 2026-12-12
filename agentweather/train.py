"""Training pipeline: baseline + Ridge + Random Forest, time-based validation, model registry.

  python -m agentweather.train                          # read Hopsworks, train, register if better
  python -m agentweather.train --no-register            # train and report only
  python -m agentweather.train --features-csv f.csv     # test on a local file

What happens:
 1. Read the feature table and keep rows that have a 24 h target.
 2. Time split: the last VAL_DAYS days are validation; a 24 h gap before them is dropped so a
    training target never overlaps the validation period.
 3. For every metric: score the naive baseline (value right now = value 24 h before the target
    time), then fit Ridge and Random Forest on the training part and score them on validation
    with RMSE, MAE and R2.
 4. Register the better of the two per metric, but only if it beats the model already in the
    registry on THIS validation window (the old model is re-scored, not just its stored number).
"""
import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .features import LIMITS, RAIN_THRESHOLD_MM, TARGET_METRICS

log = logging.getLogger("agentweather.train")

VAL_DAYS = 120
GAP_H = 24
SEED = 42
# Everything we forecast: the 8 regression targets plus the rain probability.
METRICS = TARGET_METRICS + ["rain"]
NOT_FEATURES = {"city", "ts", "has_target", "is_complete", "n_imputed", "wind_deg"}


def target_col(metric: str) -> str:
    return "target_rain_24h" if metric == "rain" else f"target_{metric}_24h"


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NOT_FEATURES and not c.startswith("target_")
            and pd.api.types.is_numeric_dtype(df[c])]


def usable_rows(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Rows with a known target and no missing feature."""
    need = cols + [target_col(m) for m in METRICS]
    return df[df["has_target"] == 1].dropna(subset=need).sort_values("ts").reset_index(drop=True)


# Extra test on last winter, when Islamabad's AQI is at its worst. Report only: it never
# changes the registered models.
WINTER = ("2025-11-01", "2026-02-28")


def split_time(df: pd.DataFrame, val_days: int = VAL_DAYS, gap_h: int = GAP_H,
               window: tuple[str, str] | None = None):
    """Validation = the last val_days days, or the given (first day, last day) window.

    Training = everything before validation minus a gap_h-hour gap, so no training target
    (24 h ahead) reaches into the validation period. With a window, data after it is unused.
    """
    if window:
        val_start = pd.Timestamp(window[0], tz="UTC")
        val_end = pd.Timestamp(window[1], tz="UTC") + pd.Timedelta(days=1)
        val = df[(df["ts"] >= val_start) & (df["ts"] < val_end)]
    else:
        val_start = df["ts"].max() - pd.Timedelta(days=val_days)
        val = df[df["ts"] >= val_start]
    train = df[df["ts"] < val_start - pd.Timedelta(hours=gap_h)]
    return train, val


def naive_prediction(df: pd.DataFrame, metric: str) -> np.ndarray:
    """Tomorrow looks like now."""
    if metric == "rain":
        return (df["precip_mm"] >= RAIN_THRESHOLD_MM).astype("float64").to_numpy()
    return df[metric].to_numpy()


def clip(pred: np.ndarray, metric: str) -> np.ndarray:
    lo, hi = (0.0, 1.0) if metric == "rain" else LIMITS.get(metric, (None, None))
    if lo is None and hi is None:   # e.g. temperature has no hard limits
        return pred
    return np.clip(pred, lo, hi)


def score(y_true, y_pred) -> dict:
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred))}


def make_model(family: str, metric: str):
    if metric == "rain":
        if family == "ridge":   # logistic regression is the linear family for a yes/no target
            return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=5, max_features=0.33,
                                      max_samples=0.6, n_jobs=-1, random_state=SEED)
    if family == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=[0.1, 1, 10, 100, 1000],
                                                       cv=TimeSeriesSplit(3)))
    return RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.33,
                                 max_samples=0.6, n_jobs=-1, random_state=SEED)


def predict(model, X, metric: str) -> np.ndarray:
    raw = model.predict_proba(X)[:, 1] if metric == "rain" else model.predict(X)
    return clip(np.asarray(raw, dtype="float64"), metric)


# Families that can be registered and served by the Forecast Agent today. SARIMAX and the
# LSTM are scored for comparison; they are registered only once serving support exists.
DEPLOYABLE = {"ridge", "random_forest"}


def train_all(df: pd.DataFrame, val_days: int = VAL_DAYS, with_sarimax: bool = True,
              with_lstm: bool = True, window: tuple[str, str] | None = None):
    """Return (results table, fitted models, validation frame, feature columns)."""
    cols = feature_columns(df)
    data = usable_rows(df, cols)
    train, val = split_time(data, val_days, window=window)
    if window:   # the statistical and deep models must not see anything after the window
        df = df[df["ts"] <= val["ts"].max() + pd.Timedelta(hours=24)]
    log.info("Features: %d | train rows: %d (%s to %s) | validation rows: %d (%s to %s)",
             len(cols), len(train), train["ts"].min(), train["ts"].max(),
             len(val), val["ts"].min(), val["ts"].max())

    rows, models = [], {}
    for metric in METRICS:
        y_tr, y_va = train[target_col(metric)], val[target_col(metric)]
        naive = score(y_va, naive_prediction(val, metric))
        rows.append({"metric": metric, "model": "naive", **naive, "skill": 0.0})
        for family in ("ridge", "random_forest"):
            model = make_model(family, metric).fit(train[cols], y_tr)
            s = score(y_va, predict(model, val[cols], metric))
            s["skill"] = 1 - s["rmse"] / naive["rmse"] if naive["rmse"] > 0 else float("nan")
            rows.append({"metric": metric, "model": family, **s})
            models[(metric, family)] = model
            log.info("%-14s %-13s RMSE %.3f  MAE %.3f  R2 %.3f  skill vs naive %+.1f%%",
                     metric, family, s["rmse"], s["mae"], s["r2"], 100 * s["skill"])
    if with_sarimax:
        from . import sarimax

        naive_rmse = {r["metric"]: r["rmse"] for r in rows if r["model"] == "naive"}
        for metric, pred in sarimax.evaluate(train, val, df).items():
            y_va = val[target_col(metric)].to_numpy()
            ok = ~np.isnan(pred)
            s = score(y_va[ok], clip(pred[ok], metric))
            s["skill"] = 1 - s["rmse"] / naive_rmse[metric]
            s["coverage"] = float(ok.mean())
            rows.append({"metric": metric, "model": "sarimax", **s})
            log.info("%-14s %-13s RMSE %.3f  MAE %.3f  R2 %.3f  skill vs naive %+.1f%%",
                     metric, "sarimax", s["rmse"], s["mae"], s["r2"], 100 * s["skill"])
    if with_lstm:
        from . import lstm

        naive_rmse = {r["metric"]: r["rmse"] for r in rows if r["model"] == "naive"}
        for metric, pred in lstm.train_and_predict(train, val, df).items():
            y_va = val[target_col(metric)].to_numpy()
            ok = ~np.isnan(pred)
            s = score(y_va[ok], clip(pred[ok], metric))
            s["skill"] = 1 - s["rmse"] / naive_rmse[metric]
            s["coverage"] = float(ok.mean())
            rows.append({"metric": metric, "model": "lstm", **s})
            log.info("%-14s %-13s RMSE %.3f  MAE %.3f  R2 %.3f  skill vs naive %+.1f%%",
                     metric, "lstm", s["rmse"], s["mae"], s["r2"], 100 * s["skill"])
    return pd.DataFrame(rows), models, val, cols   # not rounded: the registry compares exact scores


def best_per_metric(results: pd.DataFrame) -> dict:
    """Lowest validation RMSE among the models we can register and serve."""
    real = results[results["model"].isin(DEPLOYABLE)]
    return {m: g.sort_values("rmse").iloc[0]["model"] for m, g in real.groupby("metric")}


def winter_summary(results: pd.DataFrame, val: pd.DataFrame) -> str:
    """Short text: how hard the window was, and the best model per metric."""
    lines = [f"Winter test: {len(val)} hours, {val['ts'].min()} to {val['ts'].max()}",
             f"AQI in the window: mean {val['aqi'].mean():.0f}, "
             f"share of hours above 150 (unhealthy): {100 * (val['aqi'] > 150).mean():.0f}%"]
    for metric, g in results.groupby("metric", sort=False):
        best = g.sort_values("rmse").iloc[0]
        naive = g[g["model"] == "naive"]["rmse"].iloc[0]
        lines.append(f"  {metric:<14} best {best['model']:<13} RMSE {best['rmse']:.3f} "
                     f"(naive {naive:.3f})")
    return "\n".join(lines)


# ---------- Model registry ----------

def model_name(metric: str) -> str:
    return f"aw_{metric}_24h"


MIN_GAIN = 0.005   # the new model must be at least 0.5% better; ignores noise, avoids churn


def should_replace(new_rmse: float, current_rmse: float | None,
                   min_gain: float = MIN_GAIN) -> bool:
    """Replace only when the new model is clearly better (or there is no current model)."""
    return current_rmse is None or new_rmse < current_rmse * (1 - min_gain)


def latest_model(mr, metric: str):
    """The model in use = the NEWEST registered version, or None.

    Not get_best_model(): each version's val_rmse was measured on a different validation
    window, so those numbers cannot be compared. A new version is only registered when it
    beat the previous one on the same window, so the newest version is the best one.
    """
    try:
        versions = mr.get_models(model_name(metric)) or []
    except Exception:  # noqa: BLE001 - no model with this name yet
        return None
    return max(versions, key=lambda m: m.version) if versions else None


def load_registered(mr, metric: str):
    """(family, model, feature columns) of the model in use, or None if there is none."""
    try:
        old = latest_model(mr, metric)
        if old is None:
            return None
        folder = Path(old.download())
        model = joblib.load(folder / "model.joblib")
        cols = json.loads((folder / "columns.json").read_text())
        family = (getattr(old, "description", "") or "unknown").split()[0]
        return family, model, cols
    except Exception as exc:  # noqa: BLE001 - no model yet, or an unreadable one
        log.info("No usable registered model for %s (%s).", metric, type(exc).__name__)
        return None


def current_model_rmse(mr, metric: str, val: pd.DataFrame, loaded=None):
    """Re-score the registered model on today's validation window. None if there is none."""
    loaded = loaded or load_registered(mr, metric)
    if loaded is None:
        return None
    _, model, cols = loaded
    try:
        return score(val[target_col(metric)], predict(model, val[cols], metric))["rmse"]
    except Exception as exc:  # noqa: BLE001 - e.g. the feature columns changed
        log.info("Registered model for %s cannot be scored (%s).", metric, type(exc).__name__)
        return None


def register(mr, metric: str, family: str, model, cols: list[str], row: pd.Series,
             naive_rmse: float, example: pd.DataFrame) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        joblib.dump(model, Path(tmp) / "model.joblib", compress=3)   # ~3x smaller
        (Path(tmp) / "columns.json").write_text(json.dumps(cols))
        entry = mr.sklearn.create_model(
            name=model_name(metric),
            metrics={"val_rmse": float(row["rmse"]), "val_mae": float(row["mae"]),
                     "val_r2": float(row["r2"]), "naive_rmse": float(naive_rmse)},
            description=f"{family} forecasting {metric} 24 h ahead for {config.CITY.name}",
            input_example=example,
        )
        entry.save(tmp)


def register_all(mr, results, models, val, cols):
    """Register where clearly better. Returns (decisions, the model in use per metric)."""
    decisions, in_use = [], {}
    for metric, family in best_per_metric(results).items():
        row = results[(results["metric"] == metric) & (results["model"] == family)].iloc[0]
        naive_rmse = results[(results["metric"] == metric)
                             & (results["model"] == "naive")].iloc[0]["rmse"]
        loaded = load_registered(mr, metric)
        current = current_model_rmse(mr, metric, val, loaded)
        replace = should_replace(float(row["rmse"]), current)
        if replace:
            register(mr, metric, family, models[(metric, family)], cols, row, naive_rmse,
                     val[cols].head(1))
            in_use[metric] = (family, models[(metric, family)], cols)
        else:
            in_use[metric] = loaded
        decisions.append({"metric": metric, "best_family": family, "new_rmse": float(row["rmse"]),
                          "current_rmse": current, "registered": replace})
        log.info("%-14s best=%s new RMSE %.3f vs current %s -> %s", metric, family,
                 row["rmse"], "none" if current is None else f"{current:.3f}",
                 "REGISTERED" if replace else "kept the old model")
    return decisions, in_use


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features-csv", help="read this CSV instead of Hopsworks (testing)")
    parser.add_argument("--no-register", action="store_true", help="train and report only")
    parser.add_argument("--val-days", type=int, default=VAL_DAYS)
    parser.add_argument("--winter", action="store_true",
                        help=f"extra test on last winter {WINTER[0]} to {WINTER[1]}; "
                             "report only, nothing is registered")
    parser.add_argument("--out", default="train_output")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv()

    mr = None
    if args.features_csv:
        df = pd.read_csv(args.features_csv, parse_dates=["ts"])
    else:
        from .feature_pipeline import FEATURES_FG_NAME, FEATURES_FG_VERSION
        from .hopsworks_login import login

        project = login()
        from .hopsworks_login import read_with_retry

        df = read_with_retry(project.get_feature_store().get_feature_group(
            FEATURES_FG_NAME, version=FEATURES_FG_VERSION))
        if not args.no_register:
            mr = project.get_model_registry()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    log.info("Read %d feature rows", len(df))

    if args.winter:
        results, _, val, _ = train_all(df, window=WINTER)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        shown = results.round(4)
        shown.to_csv(out / "winter_metrics.csv", index=False)
        print(shown.to_string(index=False))
        print(winter_summary(results, val))
        return 0

    results, models, val, cols = train_all(df, args.val_days)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shown = results.round(4)
    shown.to_csv(out / "metrics.csv", index=False)
    (out / "metrics.md").write_text(shown.to_string(index=False), encoding="utf-8")
    print(shown.to_string(index=False))

    if mr is not None:
        decisions, in_use = register_all(mr, results, models, val, cols)
        pd.DataFrame(decisions).to_csv(out / "registry_decisions.csv", index=False)
    else:
        in_use = {m: (f, models[(m, f)], cols) for m, f in best_per_metric(results).items()}

    from . import explain

    table = explain.explain(in_use, val)
    if len(table):
        table.round(6).to_csv(out / "shap_importance.csv", index=False)
        explain.by_group(table).round(4).to_csv(out / "shap_by_group.csv", index=False)
        if mr is not None:
            explain.save(project.get_feature_store(), table, pd.Timestamp.now(tz="UTC"))
            log.info("Saved SHAP importance for %d metrics to Hopsworks.",
                     table["metric"].nunique())
    return 0


if __name__ == "__main__":
    sys.exit(main())
