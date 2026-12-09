"""SHAP explanations for the registered model of every forecast.

For each metric we explain the model that training chose (Ridge / logistic regression or
Random Forest) on a sample of validation hours. SHAP splits each forecast into one
contribution per input feature: contributions add up to (forecast - average forecast).

  * Linear models: exact SHAP values, coef * (scaled x - its mean). For the rain
    probability these are in log-odds.
  * Random Forest: shap.TreeExplainer (exact for trees). For rain: the probability of rain.

Output per metric and feature: mean |SHAP| (how much the feature moves the forecast, in the
metric's own units) and mean SHAP (its average direction), plus its rank. Features are also
grouped by the measurement they come from (all aqi lags and averages count as "aqi").
"""
import logging
import re

import numpy as np
import pandas as pd

log = logging.getLogger("agentweather.explain")

SAMPLE = 200   # enough hours for stable importance; tree SHAP costs ~0.25 s per hour
SEED = 42
EXPLAIN_FG_NAME = "model_explanations"
EXPLAIN_FG_VERSION = 1
_TIME = {"hour", "day_of_week", "month", "hour_sin", "hour_cos", "doy_sin", "doy_cos"}


def feature_group_of(feature: str) -> str:
    """'aqi_lag24h' -> 'aqi', 'temp_c_mean6h' -> 'temp_c', 'hour_sin' -> 'time of day/year'."""
    if feature in _TIME:
        return "time of day/year"
    return re.sub(r"_(lag\d+h|diff\d+h|mean\d+h|std\d+h)$", "", feature)


def shap_values(model, X: pd.DataFrame, metric: str) -> np.ndarray:
    """(rows x features) SHAP values for one fitted model."""
    steps = getattr(model, "named_steps", None)
    if steps:                                   # scaler + linear model
        scaler, linear = list(steps.values())
        Z = scaler.transform(X)
        coef = np.ravel(linear.coef_)
        return (Z - Z.mean(axis=0)) * coef
    import shap

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X, check_additivity=False)
    if metric == "rain":                        # classifier: keep the "rain" class
        values = values[1] if isinstance(values, list) else values[..., 1]
    return np.asarray(values)


def explain(in_use: dict, val: pd.DataFrame, sample: int = SAMPLE) -> pd.DataFrame:
    """Importance table. in_use: {metric: (family, fitted model, its feature columns)}."""
    picked = val.sample(min(sample, len(val)), random_state=SEED)
    rows = []
    for metric, entry in in_use.items():
        if entry is None:
            continue
        family, model, cols = entry
        X = picked[cols]
        try:
            sv = shap_values(model, X, metric)
        except Exception as exc:  # noqa: BLE001 - one failure must not stop training
            log.warning("SHAP for %s failed: %s", metric, exc)
            continue
        imp = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv).mean(axis=0),
                            "mean_shap": sv.mean(axis=0)})
        imp["group"] = imp["feature"].map(feature_group_of)
        imp = imp.sort_values("mean_abs_shap", ascending=False)
        imp["rank"] = np.arange(1, len(imp) + 1)
        imp.insert(0, "model", family)
        imp.insert(0, "metric", metric)
        rows.append(imp)
        top = ", ".join(f"{f} {v:.3g}" for f, v in
                        imp[["feature", "mean_abs_shap"]].head(3).itertuples(index=False))
        log.info("SHAP %-14s %-13s top: %s", metric, family, top)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def by_group(table: pd.DataFrame) -> pd.DataFrame:
    """Importance summed per measurement group, as a share of the metric's total."""
    g = table.groupby(["metric", "model", "group"], as_index=False)["mean_abs_shap"].sum()
    g["share"] = g["mean_abs_shap"] / g.groupby("metric")["mean_abs_shap"].transform("sum")
    return g.sort_values(["metric", "share"], ascending=[True, False])


def save(fs, table: pd.DataFrame, run_ts: pd.Timestamp) -> None:
    """Keep only the latest explanation per (metric, feature) in Hopsworks."""
    from .hopsworks_login import no_statistics
    from .ingest import _insert_with_retry

    df = table.copy()
    df["run_ts"] = run_ts
    df["rank"] = df["rank"].astype("int64")
    fg = no_statistics(fs.get_or_create_feature_group(
        name=EXPLAIN_FG_NAME, version=EXPLAIN_FG_VERSION,
        description="Latest SHAP importance per forecast metric and input feature.",
        primary_key=["metric", "feature"], event_time="run_ts", online_enabled=False,
        statistics_config=False,
    ))
    _insert_with_retry(fg, df)
