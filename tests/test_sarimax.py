import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from agentweather import sarimax  # noqa: E402


def _series(days=40, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=24 * days, freq="h", tz="UTC")
    h = np.arange(len(idx))
    y = 15 + 6 * np.sin(2 * np.pi * h / 24) + np.cumsum(rng.normal(0, 0.05, len(idx)))
    return pd.Series(y + rng.normal(0, 0.5, len(idx)), index=idx)


def test_fast_forecast_matches_statsmodels():
    y = _series()
    res = sarimax.fit(y[: 24 * 30])
    fast = sarimax.forecast_from_every_hour(res, y)
    # statsmodels' own 24-step forecast from the last training hour
    origin = y.index[24 * 30 - 1]
    expected = res.forecast(24).iloc[-1]
    assert fast[origin] == pytest.approx(expected, rel=1e-6, abs=1e-6)
    # and from a later hour, with data the fit never saw
    origin2 = y.index[24 * 35]
    res2 = res.apply(y[: 24 * 35 + 1])
    assert fast[origin2] == pytest.approx(res2.forecast(24).iloc[-1], rel=1e-6, abs=1e-6)


def test_forecast_uses_only_the_past():
    y = _series()
    res = sarimax.fit(y[: 24 * 30])
    a = sarimax.forecast_from_every_hour(res, y)
    y2 = y.copy()
    y2.iloc[24 * 36:] += 100                      # change the future only
    b = sarimax.forecast_from_every_hour(res, y2)
    origin = y.index[24 * 36 - 1]
    assert a[origin] == pytest.approx(b[origin])


def test_evaluate_aligns_to_validation_rows():
    y = _series()
    df = pd.DataFrame({"ts": y.index, "temp_c": y.values})
    train, val = df.iloc[: 24 * 30], df.iloc[24 * 31: 24 * 39]
    preds = sarimax.evaluate(train, val, df, metrics=["temp_c"], fit_days=20)
    assert len(preds["temp_c"]) == len(val)
    target = df.set_index("ts")["temp_c"].shift(-24).reindex(val["ts"]).to_numpy()
    rmse = float(np.sqrt(np.nanmean((preds["temp_c"] - target) ** 2)))
    assert rmse < 2.0
