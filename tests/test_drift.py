import numpy as np
import pandas as pd

from agentweather import drift

NOW = pd.Timestamp("2026-12-21 03:00", tz="UTC")


def _feats(shift_live=0.0, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range(pd.Timestamp("2023-01-01", tz="UTC"), NOW, freq="h")
    doy = ts.dayofyear.to_numpy()
    temp = 20 - 12 * np.cos(2 * np.pi * (doy - 15) / 365) + rng.normal(0, 2, len(ts))
    df = pd.DataFrame({"ts": ts, "temp_c": temp, "aqi": 100 + rng.normal(0, 20, len(ts)),
                       "precip_mm": np.where(rng.random(len(ts)) < 0.1, 1.0, 0.0)})
    live = df["ts"] >= NOW - pd.Timedelta(days=drift.LIVE_DAYS)
    df.loc[live, "aqi"] += shift_live
    return df


def test_psi_is_small_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 5000)
    assert drift.psi(a, rng.normal(0, 1, 500)) < 0.1
    assert drift.psi(a, rng.normal(2, 1, 500)) > drift.PSI_THRESHOLD


def test_winter_is_not_drift_when_compared_with_earlier_winters():
    rows = {r["metric"]: r for r in drift.data_drift(_feats(), NOW)}
    assert rows["temp_c"]["drifted"] == 0          # seasonal reference: no false alarm
    all_year = drift.psi(_feats()["temp_c"].to_numpy(),
                         _feats()["temp_c"].tail(24 * 7).to_numpy())
    assert all_year > drift.PSI_THRESHOLD          # an all-year reference would cry wolf


def test_a_real_shift_is_detected():
    rows = {r["metric"]: r for r in drift.data_drift(_feats(shift_live=60), NOW)}
    assert rows["aqi"]["drifted"] == 1 and rows["temp_c"]["drifted"] == 0


def _ledger(feats, error):
    f = feats.set_index("ts")
    targets = pd.date_range(NOW - pd.Timedelta(days=7) + pd.Timedelta(hours=1), NOW,
                            freq="h")
    return pd.DataFrame({"metric": "temp_c", "target_ts": targets,
                         "value": f.loc[targets, "temp_c"].to_numpy() + error})


def test_model_drift_compares_recent_error_with_the_usual_error():
    feats = _feats()
    ok = drift.model_drift(_ledger(feats, 1.0), feats, {"temp_c": 1.0}, NOW)
    bad = drift.model_drift(_ledger(feats, 3.0), feats, {"temp_c": 1.0}, NOW)
    assert ok[0]["score"] == np.float64(1.0) and ok[0]["drifted"] == 0
    assert bad[0]["score"] == np.float64(3.0) and bad[0]["drifted"] == 1


def test_too_few_hours_gives_no_verdict():
    feats = _feats()
    led = _ledger(feats, 3.0).tail(10)
    assert drift.model_drift(led, feats, {"temp_c": 1.0}, NOW)[0]["drifted"] == 0


def test_rain_actual_is_whether_it_rained():
    feats = _feats()
    led = pd.DataFrame({"metric": ["rain"], "target_ts": [NOW], "value": [0.7]})
    j = drift.actuals_for(led, feats)
    assert j["actual"].iloc[0] in (0.0, 1.0)


def test_daily_slot_and_retrain_cooldown():
    after = pd.Timestamp("2026-12-21 02:30", tz="UTC")      # 07:30 local
    assert drift.due(after, None)
    assert not drift.due(after, after - pd.Timedelta(minutes=10))
    assert not drift.due(pd.Timestamp("2026-12-21 01:00", tz="UTC"), None)
    checks = [{"metric": "aqi", "drift_type": "data", "score": 0.4, "threshold": 0.25,
               "samples": 168, "reference": "x", "drifted": 1}]
    log, act = drift.decide(checks, None, NOW)
    assert act == {"alert": True, "retrain": True, "summary": act["summary"]}
    assert log["action"].iloc[0] == "team alerted, retraining requested"
    _, act2 = drift.decide(checks, NOW - pd.Timedelta(hours=3), NOW)
    assert act2["alert"] and not act2["retrain"]
    quiet = [dict(checks[0], drifted=0, score=0.05)]
    log3, act3 = drift.decide(quiet, None, NOW)
    assert not act3["alert"] and log3["action"].iloc[0] == "none"


def test_threshold_is_learned_from_normal_weeks():
    """Weather that changes week to week (slow weather regimes) gives a high PSI in normal
    weeks; the learned threshold sits above that, so an ordinary week is not drift, but a
    shift far beyond anything seen in the history still is."""
    rng = np.random.default_rng(3)
    ts = pd.date_range(pd.Timestamp("2023-01-01", tz="UTC"), NOW, freq="h")
    weekly = np.repeat(rng.normal(0, 25, len(ts) // 168 + 1), 168)[:len(ts)]
    df = pd.DataFrame({"ts": ts, "aqi": 120 + weekly + rng.normal(0, 5, len(ts))})
    limits = drift.calibrated_thresholds(df, NOW - pd.Timedelta(days=drift.LIVE_DAYS))
    assert limits["aqi"] > 1.0                                # normal weeks already exceed 0.25
    assert {r["metric"]: r for r in drift.data_drift(df, NOW)}["aqi"]["drifted"] == 0
    live = df["ts"] >= NOW - pd.Timedelta(days=drift.LIVE_DAYS)
    df.loc[live, "aqi"] += 300
    assert {r["metric"]: r for r in drift.data_drift(df, NOW)}["aqi"]["drifted"] == 1
