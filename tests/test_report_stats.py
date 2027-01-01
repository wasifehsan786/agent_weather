import numpy as np
import pandas as pd

from agentweather import report_stats as R
from agentweather.sources import RAW_COLUMNS


def _raw():
    ts = pd.date_range("2026-01-01", periods=60, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.uniform(1, 50, len(ts)) for c in RAW_COLUMNS})
    df["ow_wind_deg"] = df["om_wind_deg"] = 90.0
    df["ts"] = ts
    df["ow_ok"] = df["aq_ok"] = 0
    df["om_ok"] = 1
    df.loc[40:, ["ow_ok", "aq_ok"]] = 1          # last 20 hours are live
    df.loc[45, "ow_temp_c"] = np.nan             # live hour: backup source used
    df.loc[10:12, "om_us_aqi"] = np.nan          # 3-hour gap -> filled
    df.loc[20:29, "om_us_aqi"] = np.nan          # 10-hour gap -> left empty
    return df.drop(index=[50, 51])               # two live hours never arrived


def test_data_stats_counts():
    s = R.data_stats(_raw())
    cov = s["coverage"]
    assert cov["rows_total"] == 58 and cov["rows_live"] == 18 and cov["rows_backfilled"] == 40
    assert cov["live_hours_expected"] == 20 and cov["live_hours_missing"] == 2
    assert cov["live_hours_missing_by_day"] == {"2026-01-03": 2}
    assert s["fallback_use_live_hours"]["temp_c"]["hours_used_backup"] == 1
    imp = s["imputation"]
    assert imp["hours_missing_from_table"] == 2
    aqi = imp["per_metric"]["aqi"]
    assert aqi["empty_after_fusion"] == 15          # 3 + 10 + 2 missing hours
    assert aqi["filled_by_imputation"] == 5         # the 3-hour and the 2-hour gaps
    assert aqi["left_empty_long_gap"] == 10
    assert "temperature (degC)" in s["agreement_live_hours"]


def test_model_history_newest_is_in_use():
    class V:
        def __init__(self, version, family, rmse):
            self.version, self.description = version, f"{family} forecasting aqi 24 h ahead"
            self.training_metrics = {"val_rmse": rmse, "naive_rmse": 20.0}
            self.created = 1765000000000 + version

    class MR:
        def get_models(self, name):
            return [V(2, "ridge", 16.9), V(1, "random_forest", 17.5)] if "aqi" in name else []

    h = R.model_history(MR())
    assert h["aqi"]["versions"] == 2
    assert h["aqi"]["in_use"]["family"] == "ridge" and h["aqi"]["in_use"]["val_rmse"] == 16.9
    assert h["temp_c"]["in_use"] is None


def _agents_data():
    hours = pd.date_range("2026-12-20", periods=96, freq="h", tz="UTC")
    feats = pd.DataFrame({"ts": hours, "aqi": 120.0, "temp_c": 10.0, "precip_mm": 0.0,
                          "humidity_pct": 60.0, "uv_index": 2.0, "wind_speed_ms": 1.0,
                          "wind_sin": 0.0, "wind_cos": 1.0})
    feats.loc[feats["ts"] >= hours[60], "aqi"] = 160.0   # unhealthy from hour 60
    rows = []
    for issued in (hours[30], hours[50]):                  # two hourly runs
        for k in range(1, 25):
            t = issued + pd.Timedelta(hours=k)
            for m, v in {"aqi": 130.0, "temp_c": 10.5, "precip_mm": 0.0,
                         "humidity_pct": 60.0, "uv_index": 2.0,
                         "wind_speed_ms": 1.0}.items():
                rows.append({"city": "islamabad", "base_ts": t - pd.Timedelta(hours=24),
                             "metric": m, "target_ts": t, "value": v, "model_family": "ridge",
                             "model_version": 1, "issued_ts": issued, "stale": 0,
                             "horizon_h": 24, "state_json": ""})
    rows.append({"metric": "_agent_state", "issued_ts": hours[50], "target_ts": hours[50],
                 "value": 0.0, "state_json": "{}", "base_ts": hours[50]})
    return pd.DataFrame(rows), feats


def test_alert_quality_hits_and_misses():
    ledger, feats = _agents_data()
    q = R.alert_quality(ledger, feats)
    assert q["runs_checked"] == 2
    aqi = q["rule_groups"]["aqi max"]
    # both runs forecast AQI 130 (advisory): run 1 observed 120 (advisory) -> hit, same level;
    # run 2 observed up to 160 (warning) -> hit, level too low
    assert aqi["hit"] == 2 and aqi["same_level"] == 1 and aqi["precision_pct"] == 100.0
    assert q["aqi_level_forecast_vs_observed"] == {"advisory -> advisory": 1,
                                                   "advisory -> warning": 1}
    assert "temp_c min" in q["rule_groups_never_triggered"]


def test_live_accuracy_and_llm_and_drift():
    ledger, feats = _agents_data()
    acc = R.live_accuracy(ledger, feats)
    assert acc["temp_c"]["rmse"] == 0.5 and acc["temp_c"]["naive_rmse"] == 0.0
    calls = pd.DataFrame({"ts": pd.Timestamp("2026-12-20", tz="UTC"),
                          "agent": ["alert", "alert", "report"],
                          "model": ["m1", "m2", "m1"], "status": ["http_error", "ok", "ok"],
                          "error": ["HTTP 503: busy", "", ""], "latency_ms": [900, 2000, 4000]})
    llm = R.llm_calls(calls, calls[calls["status"] != "ok"])
    assert llm["failed"] == 1 and llm["failure_reasons"] == {"http_error: HTTP 503": 1}
    assert llm["by_agent"]["alert"] == {"calls": 2, "ok": 1, "failed": 1}
    d = pd.DataFrame({"ts": [pd.Timestamp("2026-12-20", tz="UTC")] * 2, "drift_type": "data",
                      "metric": ["aqi", "temp_c"], "score": [2.0, 0.1], "threshold": 0.25,
                      "drifted": [1, 0], "samples": 168,
                      "action": ["team alerted, retraining requested", "none"]})
    ds = R.drift_summary(d)
    assert ds["checks"] == 1 and ds["events"] == 1 and ds["retraining_requested"] == 1
    s = R.agent_stats(ledger, feats, None, None, calls, None, d)
    assert s["forecast_agent"]["runs"] == 2 and s["forecast_agent"]["forecasts"] == 288


def test_alert_window_built_from_last_24_runs():
    """Real runs forecast ONE hour each (24 h ahead); the agent's window is the newest forecast
    for each of the next 24 hours, taken from the last 24 runs."""
    hours = pd.date_range("2026-12-20", periods=120, freq="h", tz="UTC")
    feats = pd.DataFrame({"ts": hours, "aqi": 160.0, "temp_c": 10.0, "precip_mm": 0.0,
                          "humidity_pct": 60.0, "uv_index": 2.0, "wind_speed_ms": 1.0,
                          "wind_sin": 0.0, "wind_cos": 1.0})
    rows = [{"metric": "aqi", "issued_ts": t, "target_ts": t + pd.Timedelta(hours=24),
             "base_ts": t, "value": 155.0, "stale": 0} for t in hours[:60]]
    q = R.alert_quality(pd.DataFrame(rows), feats)
    # first full window exists at run 23 (targets 24..47 h); the last runs whose 24 h are all
    # observed end at hour 95 -> runs 23..59 = 37 runs, all "warning" forecast and observed
    assert q["runs_checked"] == 37
    assert q["rule_groups"]["aqi max"]["hit"] == 37
    assert q["aqi_level_forecast_vs_observed"] == {"warning -> warning": 37}


def test_psi_baseline_counts_weeks():
    hours = pd.date_range("2023-01-01", "2026-12-31", freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    feats = pd.DataFrame({"ts": hours, "aqi": rng.normal(100, 10, len(hours))})
    b = R.psi_baseline(feats, pd.Timestamp("2026-12-31", tz="UTC"))
    assert b["weeks"] >= 90 and b["aqi"]["weeks_over_fixed_threshold_pct"] == 0.0
    assert b["aqi"]["calibrated_threshold"] == 0.25      # never below the rule of thumb
