import numpy as np
import pandas as pd
import pytest

from agentweather import forecast


class _Const:
    """A stand-in model that always predicts the same number."""

    def __init__(self, v):
        self.v = v

    def predict(self, X):
        return np.full(len(X), self.v)

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.v), np.full(len(X), self.v)])


def _feats():
    ts = pd.date_range("2026-12-12 00:00", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame({"ts": ts, "a": [1.0, 2, 3, 4, np.nan], "b": [1.0, 1, 1, 1, 1]})
    return df


def test_uses_newest_complete_row_and_targets_24h_later():
    now = pd.Timestamp("2026-12-12 04:30", tz="UTC")
    loaded = {"temp_c": ("random_forest", _Const(10.0), ["a", "b"]),
              "uv_index": ("ridge", _Const(2.0), ["b"])}
    rows = forecast.make_forecasts(_feats(), loaded, {"temp_c": 3, "uv_index": 1}, now)
    temp = rows.set_index("metric").loc["temp_c"]
    assert temp["base_ts"] == pd.Timestamp("2026-12-12 03:00", tz="UTC")   # 04:00 lacks "a"
    assert temp["target_ts"] == pd.Timestamp("2026-12-13 03:00", tz="UTC")
    assert temp["value"] == 10.0 and temp["model_version"] == 3
    uv = rows.set_index("metric").loc["uv_index"]
    assert uv["base_ts"] == pd.Timestamp("2026-12-12 04:00", tz="UTC")
    assert rows["stale"].sum() == 0


def test_wind_direction_is_rebuilt_from_sin_and_cos():
    now = pd.Timestamp("2026-12-12 04:30", tz="UTC")
    loaded = {"wind_sin": ("ridge", _Const(1.0), ["b"]),
              "wind_cos": ("ridge", _Const(0.0), ["b"])}
    rows = forecast.make_forecasts(_feats(), loaded, {"wind_sin": 1, "wind_cos": 1}, now)
    assert rows.set_index("metric").loc["wind_deg", "value"] == pytest.approx(90.0)
    assert forecast.wind_deg(0.0, -1.0) == pytest.approx(180.0)
    assert forecast.wind_deg(-1.0, 0.0) == pytest.approx(270.0)


def test_rain_is_a_probability_and_old_base_is_flagged_stale():
    now = pd.Timestamp("2026-12-12 12:00", tz="UTC")       # 8 h after the newest row
    loaded = {"rain": ("random_forest", _Const(0.3), ["b"])}
    rows = forecast.make_forecasts(_feats(), loaded, {"rain": 2}, now)
    r = rows.iloc[0]
    assert r["value"] == pytest.approx(0.3) and r["stale"] == 1


def test_ledger_columns():
    now = pd.Timestamp("2026-12-12 04:30", tz="UTC")
    rows = forecast.make_forecasts(_feats(), {"temp_c": ("ridge", _Const(5.0), ["b"])},
                                   {"temp_c": 1}, now)
    assert list(rows.columns) == ["city", "base_ts", "metric", "target_ts", "value",
                                  "model_family", "model_version", "issued_ts", "stale",
                                  "horizon_h", "state_json"]
    assert (rows["state_json"] == "").all()
