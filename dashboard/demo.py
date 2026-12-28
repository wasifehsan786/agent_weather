"""Made-up data with the same tables and columns as Hopsworks, for tests and local preview.

Used only when AW_DASHBOARD_DEMO is set; the deployed dashboard reads Hopsworks.
"""
import json

import numpy as np
import pandas as pd

from agentweather.alerts import AUDIENCES
from agentweather.forecast import LEDGER_COLUMNS, STATE_METRIC


def demo_data(now: pd.Timestamp) -> dict:
    rng = np.random.default_rng(0)
    now = now.floor("h")
    hours = pd.date_range(now - pd.Timedelta(hours=23), now, freq="h")
    led = []
    base = {"aqi": 150, "temp_c": 9, "rain": 0.1, "precip_mm": 0.05, "humidity_pct": 70,
            "uv_index": 1.5, "wind_speed_ms": 2, "wind_deg": 320}
    for b in hours:
        h = (b.hour + 5) % 24
        day = np.sin(np.pi * (h - 6) / 12) if 6 <= h <= 18 else 0
        vals = {**base, "temp_c": 6 + 8 * day, "uv_index": 4 * day,
                "aqi": 140 + 30 * rng.random()}
        for m, v in vals.items():
            led.append({"city": "islamabad", "base_ts": b, "metric": m,
                        "target_ts": b + pd.Timedelta(hours=24), "value": float(v),
                        "model_family": "random_forest", "model_version": 3, "issued_ts": b,
                        "stale": 0, "horizon_h": 24, "state_json": ""})
        texts = {a: f"Demo {a} message, AQI 168." for a in AUDIENCES}
        state = {"alerts": {"issued_ts": b.isoformat(), "signature": "aqi:max:warning",
                            "text_source": "llm",
                            "rows": [{"metric": "aqi", "kind": "max", "level": "warning",
                                      **texts}]}}
        led.append({"city": "islamabad", "base_ts": b, "metric": STATE_METRIC,
                    "target_ts": b, "value": 0.0, "model_family": "graph",
                    "model_version": 0, "issued_ts": b, "stale": 0, "horizon_h": 0,
                    "state_json": json.dumps(state)})
    ledger = pd.DataFrame(led)[LEDGER_COLUMNS]

    reports = pd.DataFrame([{
        "city": "islamabad", "issued_ts": now - pd.Timedelta(hours=2), "reason": "daily",
        "headline": "Demo: unhealthy air expected over Islamabad",
        "body": "This is demo text. " * 20, "text_source": "llm", "alert_count": 1,
        "facts_json": "{}"}])
    alerts = pd.DataFrame([{"city": "islamabad", "issued_ts": now, "metric": "aqi",
                            "kind": "max", "level": "warning", "hazard": "Unhealthy air",
                            "value": 168.0, **{a: "demo" for a in AUDIENCES}}])
    days = pd.date_range(now - pd.Timedelta(days=6), now, freq="D")
    drift = pd.DataFrame([{"ts": d, "metric": m, "drift_type": t, "score": s,
                           "threshold": th, "samples": 168, "reference": "demo",
                           "drifted": int(s >= th), "action": "none"}
                          for d in days for m, t, s, th in
                          [("aqi", "data", 1.7, 0.25), ("temp_c", "data", 0.1, 0.25),
                           ("humidity_pct", "model", 2.0, 1.5), ("aqi", "model", 0.9, 1.5)]])
    calls = pd.DataFrame([{"call_id": str(i), "ts": now - pd.Timedelta(hours=i),
                           "agent": "alert" if i % 2 else "report",
                           "model": "gemini-flash-latest", "prompt": "p", "response": "r",
                           "latency_ms": 1500 + 100 * i, "status": "ok" if i % 5 else
                           "timeout", "error": "" if i % 5 else "no answer within 40 s"}
                          for i in range(20)])
    failures = calls[calls["status"] != "ok"]
    feats_names = ["aqi_lag24h", "aqi", "pm2_5_mean24h", "hour_sin", "temp_c", "temp_c_lag24h"]
    shap = pd.DataFrame([{"metric": m, "model": "ridge", "feature": f,
                          "mean_abs_shap": float(rng.random()), "mean_shap": 0.0,
                          "group": f.split("_lag")[0].split("_mean")[0].replace(
                              "hour_sin", "time of day/year"), "rank": i + 1}
                         for m in ("aqi", "temp_c") for i, f in enumerate(feats_names)])
    ts = pd.date_range(pd.Timestamp("2025-01-01", tz="UTC"), now, freq="h")
    feats = pd.DataFrame({"ts": ts})
    for i, m in enumerate(["aqi", "pm2_5", "pm10", "temp_c", "precip_mm", "humidity_pct",
                           "uv_index", "wind_speed_ms"]):
        feats[m] = 50 + 10 * np.sin(np.arange(len(ts)) / 24 + i) + rng.normal(0, 3, len(ts))
    models = pd.DataFrame([{"metric": "aqi", "model": "ridge", "version": 1, "val_rmse": 16.3,
                            "naive_rmse": 18.6, "val_r2": 0.6,
                            "better_than_naive_pct": 12.4}])
    return {"ledger": ledger, "reports": reports, "alerts": alerts, "drift": drift,
            "calls": calls, "failures": failures, "shap": shap, "features": feats,
            "models": models}
