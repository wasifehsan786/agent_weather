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
