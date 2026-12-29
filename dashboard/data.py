"""Data for the dashboard: read from Hopsworks (or demo data) and shape it for display.

Everything that turns raw tables into what a panel shows is a plain function here, so it
can be tested without Streamlit or Hopsworks.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # the agentweather package
sys.path.insert(0, str(HERE))          # demo.py

from agentweather import config  # noqa: E402
from agentweather.alerts import ALERTS_FG_NAME, ALERTS_FG_VERSION, next_24h  # noqa: E402
from agentweather.drift import DRIFT_FG_NAME, DRIFT_FG_VERSION  # noqa: E402
from agentweather.explain import EXPLAIN_FG_NAME, EXPLAIN_FG_VERSION  # noqa: E402
from agentweather.forecast import (LEDGER_FG_NAME, LEDGER_FG_VERSION,  # noqa: E402
                                   STATE_METRIC, forecasts_only)
from agentweather.report import (REPORTS_FG_NAME, REPORTS_FG_VERSION,  # noqa: E402
                                 aqi_category, compass)

LOCAL_TZ = "Asia/Karachi"
CALL_LOG_FG = ("agent_call_log", 1)
FAILURE_LOG_FG = ("agent_failure_log", 1)
FEATURES_FG = ("weather_features", 1)

# The six metrics the brief asks for, as the dashboard shows them.
METRICS = {
    "aqi": ("Air quality (US AQI)", ""),
    "temp_c": ("Temperature", "°C"),
    "rain": ("Chance of rain", "%"),
    "precip_mm": ("Precipitation", "mm/h"),
    "humidity_pct": ("Humidity", "%"),
    "uv_index": ("UV index", ""),
    "wind_speed_ms": ("Wind speed", "m/s"),
    "wind_deg": ("Wind direction", "°"),
}
EDA_METRICS = ["aqi", "pm2_5", "pm10", "temp_c", "precip_mm", "humidity_pct", "uv_index",
               "wind_speed_ms"]


# ---------- shaping (pure functions) ----------

def to_local(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True).dt.tz_convert(LOCAL_TZ)


def outlook(ledger: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Newest forecast for each of the next 24 hours, per metric, in local time."""
    w = next_24h(forecasts_only(ledger), now)
    if w.empty:
        return pd.DataFrame(columns=["metric", "target_ts", "value", "model_family",
                                     "model_version", "time"])
    w = w[["metric", "target_ts", "value", "model_family", "model_version"]].copy()
    w.loc[w["metric"] == "rain", "value"] *= 100
    w["time"] = to_local(w["target_ts"])
    return w


def summary_cards(out: pd.DataFrame) -> list[dict]:
    """One card per metric: the next-hour value and the 24 h range."""
    cards = []
    for metric, (label, unit) in METRICS.items():
        s = out[out["metric"] == metric].sort_values("time")
        if s.empty:
            continue
        nxt, lo, hi = s["value"].iloc[0], s["value"].min(), s["value"].max()
        if metric == "wind_deg":
            short = "".join(w[0].upper() for w in compass(nxt).split("-"))
            text, extra = f"{short} · {nxt:.0f}°", f"blowing from the {compass(nxt)}"
        elif metric == "aqi":
            text, extra = f"{nxt:.0f}", f"{aqi_category(hi)} at worst (max {hi:.0f})"
        else:
            fmt = "{:.0f}" if metric in ("rain", "humidity_pct") else "{:.1f}"
            text = fmt.format(nxt) + (f" {unit}" if unit else "")
            extra = f"24 h range {fmt.format(lo)} to {fmt.format(hi)}"
        cards.append({"metric": metric, "label": label, "value": text, "detail": extra})
    return cards


def shared_states(ledger: pd.DataFrame) -> pd.DataFrame:
    """The agents' saved state, one row per run, newest last."""
    if ledger is None or ledger.empty:
        return pd.DataFrame(columns=["issued_ts", "state"])
    s = ledger[ledger["metric"] == STATE_METRIC].copy()
    s["issued_ts"] = pd.to_datetime(s["issued_ts"], utc=True)
    s["state"] = s["state_json"].map(lambda j: json.loads(j) if j else {})
    return s.sort_values("issued_ts")[["issued_ts", "state"]]


def current_alerts(ledger: pd.DataFrame) -> pd.DataFrame:
    """The alerts of the newest agents run (from the shared state)."""
    states = shared_states(ledger)
    if states.empty:
        return pd.DataFrame()
    a = states["state"].iloc[-1].get("alerts") or {}
    rows = pd.DataFrame(a.get("rows") or [])
    if len(rows):
        rows["issued"] = pd.Timestamp(a["issued_ts"]).tz_convert(LOCAL_TZ)
    return rows


def alert_timeline(ledger: pd.DataFrame) -> pd.DataFrame:
    """Highest alert level per hour, from every saved state."""
    order = {"advisory": 1, "warning": 2, "danger": 3, "emergency": 4}
    rows = []
    for r in shared_states(ledger).itertuples():
        alerts = (r.state.get("alerts") or {}).get("rows") or []
        top = max((order.get(a["level"], 0) for a in alerts), default=0)
        rows.append({"time": r.issued_ts.tz_convert(LOCAL_TZ), "level": top,
                     "alerts": ", ".join(f"{a['metric']} {a['level']}" for a in alerts)})
    return pd.DataFrame(rows)


def call_stats(calls: pd.DataFrame) -> dict:
    if calls is None or calls.empty:
        return {"calls": 0, "ok": 0, "failed": 0, "success_pct": None, "median_ms": None}
    ok = calls["status"] == "ok"
    return {"calls": len(calls), "ok": int(ok.sum()), "failed": int((~ok).sum()),
            "success_pct": 100 * ok.mean(),
            "median_ms": float(calls.loc[ok, "latency_ms"].median()) if ok.any() else None}


def latest_drift(drift: pd.DataFrame) -> pd.DataFrame:
    if drift is None or drift.empty:
        return pd.DataFrame()
    d = drift.copy()
    d["ts"] = pd.to_datetime(d["ts"], utc=True)
    last = d[d["ts"] == d["ts"].max()].copy()
    last["share_of_threshold"] = last["score"] / last["threshold"]
    return last.sort_values(["drift_type", "metric"])


def drift_events(drift: pd.DataFrame) -> pd.DataFrame:
    if drift is None or drift.empty:
        return pd.DataFrame()
    d = drift[drift["drifted"] == 1].copy()
    d["time"] = to_local(d["ts"])
    return d.sort_values("time", ascending=False)


def shap_groups(table: pd.DataFrame) -> pd.DataFrame:
    """Share of each input group in a metric's total SHAP importance."""
    if table is None or table.empty:
        return pd.DataFrame()
    g = table.groupby(["metric", "model", "group"], as_index=False)["mean_abs_shap"].sum()
    g["share"] = g["mean_abs_shap"] / g.groupby("metric")["mean_abs_shap"].transform("sum")
    return g.sort_values(["metric", "share"], ascending=[True, False])


def hourly_profile(feats: pd.DataFrame, metric: str) -> pd.DataFrame:
    local = to_local(feats["ts"])
    return (pd.DataFrame({"hour": local.dt.hour, "value": feats[metric]})
            .groupby("hour", as_index=False)["value"].agg(["mean", "std"]).reset_index())


def monthly(feats: pd.DataFrame, metric: str) -> pd.DataFrame:
    s = pd.Series(feats[metric].to_numpy(), index=to_local(feats["ts"]))
    m = s.resample("MS").mean()
    return pd.DataFrame({"month": m.index.tz_localize(None), "value": m.to_numpy()})


# ---------- loading ----------

def _login():
    from agentweather.hopsworks_login import login

    return login()


def _read(fs, name_version, column=None, since=None, columns=None):
    from agentweather.hopsworks_login import read_with_retry

    try:
        fg = fs.get_feature_group(name_version[0], version=name_version[1])
        if fg is None:
            return pd.DataFrame()
        q = fg.select(columns) if columns else fg
        if column and since is not None:
            q = q.filter(getattr(fg, column) >= since.to_pydatetime())
        return read_with_retry(q, attempts=2, wait_s=5)
    except Exception:  # noqa: BLE001 - a missing table shows as an empty panel
        return pd.DataFrame()


def load_all(now: pd.Timestamp) -> dict:
    """Everything the dashboard needs, from Hopsworks (or demo data)."""
    if os.environ.get("AW_DASHBOARD_DEMO"):
        from demo import demo_data

        return demo_data(now)
    project = _login()
    fs = project.get_feature_store()
    week = now - pd.Timedelta(days=7)
    data = {
        "ledger": _read(fs, (LEDGER_FG_NAME, LEDGER_FG_VERSION), "base_ts", week),
        "reports": _read(fs, (REPORTS_FG_NAME, REPORTS_FG_VERSION), "issued_ts",
                         now - pd.Timedelta(days=14)),
        "alerts": _read(fs, (ALERTS_FG_NAME, ALERTS_FG_VERSION), "issued_ts",
                        now - pd.Timedelta(days=14)),
        "drift": _read(fs, (DRIFT_FG_NAME, DRIFT_FG_VERSION), "ts",
                       now - pd.Timedelta(days=30)),
        "calls": _read(fs, CALL_LOG_FG, "ts", week),
        "failures": _read(fs, FAILURE_LOG_FG, "ts", now - pd.Timedelta(days=30)),
        "shap": _read(fs, (EXPLAIN_FG_NAME, EXPLAIN_FG_VERSION)),
        "features": _read(fs, FEATURES_FG, columns=["ts"] + EDA_METRICS),
        "models": models_in_use(project),
    }
    return data


# Same names as agentweather.train.METRICS; kept here so the dashboard does not import the
# training code (it needs scikit-learn, which the dashboard does not install).
MODEL_METRICS = ["aqi", "temp_c", "precip_mm", "humidity_pct", "uv_index", "wind_speed_ms",
                 "wind_sin", "wind_cos", "rain"]


def models_in_use(project) -> pd.DataFrame:
    """Newest registered version per metric (the model in use) with its scores."""
    rows = []
    try:
        mr = project.get_model_registry()
        handles = {}
        for metric in MODEL_METRICS:
            versions = mr.get_models(f"aw_{metric}_24h") or []
            if versions:
                handles[metric] = max(versions, key=lambda v: v.version)
        for metric, h in handles.items():
            m = getattr(h, "training_metrics", None) or {}
            rows.append({"metric": metric, "model": (h.description or "").split()[0],
                         "version": h.version, "val_rmse": m.get("val_rmse"),
                         "naive_rmse": m.get("naive_rmse"), "val_r2": m.get("val_r2")})
    except Exception:  # noqa: BLE001
        pass
    df = pd.DataFrame(rows)
    if len(df):
        df["better_than_naive_pct"] = 100 * (1 - df["val_rmse"] / df["naive_rmse"])
    return df


__all__ = ["config", "np"]
