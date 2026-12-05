"""Statistical model family: one seasonal ARIMA (SARIMAX) per metric, daily season of 24 h.

How it is evaluated, so the comparison with Ridge / Random Forest is fair:
  * Parameters are fitted once, on the last FIT_DAYS days of the TRAINING period only.
  * With those fixed parameters, a Kalman filter runs through the whole series. At every
    validation hour t it uses only data up to t, and forecasts the value at t + 24 h.
  * The forecasts are scored on exactly the same validation rows and targets as the other
    models.

The 24-step forecast from every hour comes from the state-space form directly:
    a(t+24) = T^24 a(t|t) + (I + T + ... + T^23) c,     y(t+24) = Z a(t+24) + d
which equals what statsmodels' own forecast() gives (checked in the tests), but for
thousands of forecast origins at once.

The rain yes/no target is not modelled here: ARIMA is for continuous values.
"""
import logging
import warnings

import numpy as np
import pandas as pd

log = logging.getLogger("agentweather.sarimax")

ORDER = (1, 0, 1)
SEASONAL_ORDER = (1, 1, 1, 24)
# Tried in order when a fit fails numerically (e.g. a nearly constant series).
FALLBACKS = [((1, 0, 0), (0, 1, 1, 24)), ((1, 0, 0), (0, 1, 0, 24))]
FIT_DAYS = 60
WARMUP_DAYS = 30   # the filter starts this long before validation, so its state has settled
HORIZON = 24
METRICS = ["aqi", "temp_c", "precip_mm", "humidity_pct", "uv_index",
           "wind_speed_ms", "wind_sin", "wind_cos"]


def hourly_series(df: pd.DataFrame, metric: str) -> pd.Series:
    """The metric on a complete hourly grid (missing hours stay NaN; the filter skips them)."""
    s = df.set_index("ts")[metric].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.asfreq("h")


def fit(train: pd.Series, order=ORDER, seasonal_order=SEASONAL_ORDER):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    model = SARIMAX(train, order=order, seasonal_order=seasonal_order,
                    simple_differencing=False, enforce_stationarity=True,
                    enforce_invertibility=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(disp=False, maxiter=200)


def forecast_from_every_hour(result, series: pd.Series, horizon: int = HORIZON) -> pd.Series:
    """Forecast of series[t + horizon] made at each hour t, using data up to t only.

    Index = the origin hour t (the same index as the feature row whose target it predicts).
    """
    from statsmodels.tsa.statespace import kalman_filter as kf

    # Keep only the filtered state means; the per-hour covariance matrices would need
    # several GB for a multi-year hourly series.
    keep_little = (kf.MEMORY_NO_FORECAST | kf.MEMORY_NO_PREDICTED | kf.MEMORY_NO_FILTERED_COV
                   | kf.MEMORY_NO_GAIN | kf.MEMORY_NO_SMOOTHING | kf.MEMORY_NO_STD_FORECAST)
    model = result.model.clone(series)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = model.filter(result.params, conserve_memory=keep_little)
    fr = full.filter_results
    T = fr.transition[:, :, 0]
    Z = fr.design[:, :, 0]
    c = fr.state_intercept[:, 0]
    d = fr.obs_intercept[0, 0]
    Th = np.linalg.matrix_power(T, horizon)
    acc = np.zeros_like(c)
    Tj = np.eye(T.shape[0])
    for _ in range(horizon):
        acc += Tj @ c
        Tj = Tj @ T
    states = fr.filtered_state                      # k x n, state at t given data up to t
    pred = (Z @ (Th @ states + acc[:, None]))[0] + d
    return pd.Series(pred, index=series.index)


def evaluate(train: pd.DataFrame, val: pd.DataFrame, full: pd.DataFrame,
             metrics=METRICS, fit_days: int = FIT_DAYS) -> dict:
    """Return {metric: predictions aligned to val rows}. A metric that fails is left out."""
    out = {}
    for metric in metrics:
        try:
            series = hourly_series(full, metric)
            end = train["ts"].max()
            fit_part = series[end - pd.Timedelta(days=fit_days):end]
            result, used = None, None
            for order, seasonal in [(ORDER, SEASONAL_ORDER)] + FALLBACKS:
                try:
                    result = fit(fit_part, order, seasonal)
                    run = series[val["ts"].min() - pd.Timedelta(days=WARMUP_DAYS):]
                    pred = forecast_from_every_hour(result, run)
                    used = (order, seasonal)
                    break
                except Exception as exc:  # noqa: BLE001 - try a simpler model
                    log.info("sarimax %s %s%s failed (%s), trying a simpler model",
                             metric, order, seasonal, type(exc).__name__)
            if used is None:
                raise RuntimeError("every SARIMAX order failed")
            out[metric] = pred.reindex(pd.DatetimeIndex(val["ts"])).to_numpy()
            log.info("sarimax %-14s SARIMAX%s%s fitted on %d hours, AIC %.0f", metric,
                     used[0], used[1], fit_part.notna().sum(), result.aic)
        except Exception as exc:  # noqa: BLE001 - one bad fit must not stop training
            log.warning("sarimax %s failed: %s: %s", metric, type(exc).__name__, exc)
    return out
