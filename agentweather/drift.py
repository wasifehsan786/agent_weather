"""Drift Agent: data drift and model drift, written to the drift log.

Data drift  - are the live inputs unlike the training data?
    The last LIVE_DAYS days of each key input are compared with training data from the
    same time of year (day of year within +/- SEASON_DAYS, in earlier years), so winter is
    compared with earlier winters, not with the whole year. Score: Population Stability
    Index (PSI) on 10 bins cut at the reference quantiles.
    Threshold: each input gets its own, learned from the history. The same check is run on
    every week of the two years before (weeks where nothing was wrong), and the threshold is
    the level that CALIBRATION_Q of those normal weeks stay under (never below
    PSI_THRESHOLD = 0.25          # lowest threshold allowed (the usual PSI rule of thumb)
CALIBRATION_Q = 0.99          # threshold = 99th percentile of PSI in normal weeks
CALIBRATION_DAYS = 730        # normal weeks are taken from the last two years, the usual rule of thumb). The fixed 0.25 alone fired on 97% of
    normal weeks for AQI: one week of hourly weather covers a much narrower range than six
    weeks from three earlier years, so PSI is high even when nothing has changed.

Model drift - are the forecasts worse than usual?
    Forecasts in the Forecast Ledger whose target hour has passed are joined with what
    actually happened. Each model's RMSE over the last LIVE_DAYS days is divided by its usual
    validation RMSE (stored with the model in the registry). Ratio >= 1.5 = drift.

Every check becomes a drift-log row (time, metric, drift type, score, threshold, action).
When any check crosses its threshold the team is alerted and an extra training run is
requested (at most once per RETRAIN_COOLDOWN).
"""
import logging

import numpy as np
import pandas as pd

log = logging.getLogger("agentweather.drift")

DRIFT_FG_NAME = "drift_log"
DRIFT_FG_VERSION = 1
LIVE_DAYS = 7
SEASON_DAYS = 21
PSI_THRESHOLD = 0.25          # lowest threshold allowed (the usual PSI rule of thumb)
CALIBRATION_Q = 0.99          # threshold = 99th percentile of PSI in normal weeks
CALIBRATION_DAYS = 730        # normal weeks are taken from the last two years
RATIO_THRESHOLD = 1.5
MIN_LIVE_HOURS = 72          # fewer matched hours than this: too little evidence, no verdict
RETRAIN_COOLDOWN = pd.Timedelta(hours=24)
CHECK_HOUR_LOCAL = 7
LOCAL_TZ = "Asia/Karachi"
DATA_FEATURES = ["aqi", "pm2_5", "pm10", "temp_c", "precip_mm", "humidity_pct", "uv_index",
                 "wind_speed_ms"]
MODEL_METRICS = ["aqi", "temp_c", "precip_mm", "humidity_pct", "uv_index", "wind_speed_ms",
                 "wind_sin", "wind_cos", "rain"]
RAIN_THRESHOLD_MM = 0.1


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index of current against reference."""
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.concatenate([[-np.inf], edges, [np.inf]])
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def seasonal_reference(feats: pd.DataFrame, live_start: pd.Timestamp) -> pd.DataFrame:
    """Earlier-year rows whose day of year is within SEASON_DAYS of the live window."""
    ts = pd.to_datetime(feats["ts"], utc=True)
    past = feats[ts < live_start - pd.Timedelta(days=60)]
    doy = pd.to_datetime(past["ts"], utc=True).dt.dayofyear
    mid = (live_start + pd.Timedelta(days=LIVE_DAYS / 2)).dayofyear
    dist = np.minimum((doy - mid).abs(), 366 - (doy - mid).abs())
    return past[dist <= SEASON_DAYS]


def normal_week_psi(feats: pd.DataFrame, live_start: pd.Timestamp,
                    features: list[str] | None = None) -> dict[str, np.ndarray]:
    """PSI of every week in the CALIBRATION_DAYS before the live window, each against its own
    seasonal reference: how high the score is when nothing is wrong."""
    features = [f for f in (features or DATA_FEATURES) if f in feats]
    ts = pd.to_datetime(feats["ts"], utc=True)
    f = feats.assign(ts=ts)
    end = live_start - pd.Timedelta(days=LIVE_DAYS)
    weeks = pd.date_range(live_start - pd.Timedelta(days=CALIBRATION_DAYS), end,
                          freq=f"{LIVE_DAYS}D")
    scores = {c: [] for c in features}
    for w in weeks:
        week = f[(f["ts"] >= w) & (f["ts"] < w + pd.Timedelta(days=LIVE_DAYS))]
        ref = seasonal_reference(f, w)
        if len(week) < MIN_LIVE_HOURS or len(ref) < 500:
            continue
        for c in features:
            scores[c].append(psi(ref[c].to_numpy("float64"), week[c].to_numpy("float64")))
    return {c: np.array([x for x in v if not np.isnan(x)]) for c, v in scores.items()}


def calibrated_thresholds(feats: pd.DataFrame, live_start: pd.Timestamp) -> dict[str, float]:
    out = {}
    for c, v in normal_week_psi(feats, live_start).items():
        q = float(np.quantile(v, CALIBRATION_Q)) if len(v) >= 20 else PSI_THRESHOLD
        out[c] = round(max(PSI_THRESHOLD, q), 3)
    return out


def data_drift(feats: pd.DataFrame, now: pd.Timestamp) -> list[dict]:
    live_start = now - pd.Timedelta(days=LIVE_DAYS)
    ts = pd.to_datetime(feats["ts"], utc=True)
    live = feats[ts >= live_start]
    ref = seasonal_reference(feats, live_start)
    thresholds = calibrated_thresholds(feats, live_start)
    rows = []
    for f in DATA_FEATURES:
        if f not in feats:
            continue
        n = int(live[f].notna().sum())
        score = psi(ref[f].to_numpy("float64"), live[f].to_numpy("float64"))
        limit = thresholds.get(f, PSI_THRESHOLD)
        rows.append({"metric": f, "drift_type": "data", "score": score,
                     "threshold": limit, "samples": n,
                     "reference": f"same season in earlier years ({len(ref)} hours); "
                                  f"threshold = {int(100 * CALIBRATION_Q)}th percentile of "
                                  f"PSI in normal weeks (min {PSI_THRESHOLD})",
                     "drifted": int(n >= MIN_LIVE_HOURS and score >= limit)})
    return rows


def actuals_for(ledger: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Ledger forecasts joined with the value that was later observed at the target hour."""
    f = feats.copy()
    f["ts"] = pd.to_datetime(f["ts"], utc=True)
    f = f.drop_duplicates("ts", keep="last").set_index("ts")
    if "precip_mm" in f:
        f["rain"] = (f["precip_mm"] >= RAIN_THRESHOLD_MM).astype("float64")
    led = ledger.copy()
    led["target_ts"] = pd.to_datetime(led["target_ts"], utc=True)
    led = led[led["metric"].isin(MODEL_METRICS)]
    led["actual"] = [f.at[t, m] if t in f.index and m in f.columns else np.nan
                     for t, m in zip(led["target_ts"], led["metric"])]
    return led.dropna(subset=["actual", "value"])


def model_drift(ledger: pd.DataFrame, feats: pd.DataFrame, usual: dict,
                now: pd.Timestamp) -> list[dict]:
    """usual: {metric: validation RMSE of the model in use}."""
    led = ledger.copy()
    led["target_ts"] = pd.to_datetime(led["target_ts"], utc=True)
    led = led[(led["target_ts"] <= now) &
              (led["target_ts"] > now - pd.Timedelta(days=LIVE_DAYS))]
    joined = actuals_for(led, feats)
    rows = []
    for metric in MODEL_METRICS:
        g = joined[joined["metric"] == metric]
        base = usual.get(metric)
        if not base:
            continue
        rmse = float(np.sqrt(((g["value"] - g["actual"]) ** 2).mean())) if len(g) else np.nan
        ratio = rmse / base if len(g) else np.nan
        rows.append({"metric": metric, "drift_type": "model", "score": ratio,
                     "threshold": RATIO_THRESHOLD, "samples": len(g),
                     "reference": f"recent RMSE {rmse:.3f} vs usual {base:.3f}",
                     "drifted": int(len(g) >= MIN_LIVE_HOURS and ratio >= RATIO_THRESHOLD)})
    return rows


def due(now: pd.Timestamp, last_check: pd.Timestamp | None) -> bool:
    """Once a day: the first run at or after CHECK_HOUR_LOCAL."""
    local = now.tz_convert(LOCAL_TZ)
    slot = local.normalize() + pd.Timedelta(hours=CHECK_HOUR_LOCAL)
    if local < slot:
        return False
    return last_check is None or last_check.tz_convert(LOCAL_TZ) < slot


def decide(checks: list[dict], last_retrain: pd.Timestamp | None,
           now: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Drift-log rows with the action taken, and what the workflow should do."""
    df = pd.DataFrame(checks)
    drifted = df[df["drifted"] == 1] if len(df) else df
    retrain = len(drifted) > 0 and (last_retrain is None or
                                    now - last_retrain >= RETRAIN_COOLDOWN)
    if len(df):
        df["action"] = "none"
        if len(drifted):
            df.loc[df["drifted"] == 1, "action"] = (
                "team alerted, retraining requested" if retrain
                else "team alerted (retraining already requested in the last 24 h)")
        df.insert(0, "ts", now)
    summary = "; ".join(f"{r.drift_type} drift on {r.metric} (score {r.score:.2f}, "
                        f"threshold {r.threshold})" for r in drifted.itertuples()) \
        if len(drifted) else ""
    return df, {"alert": len(drifted) > 0, "retrain": bool(retrain), "summary": summary}
