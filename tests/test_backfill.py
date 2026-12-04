from datetime import datetime, timezone

import pandas as pd

from agentweather import backfill, sources


WEATHER = {"hourly": {
    "time": ["2026-11-20T00:00", "2026-11-20T01:00", "2026-11-20T02:00"],
    "temperature_2m": [10.0, 9.5, None],
    "relative_humidity_2m": [80, 82, 85],
    "precipitation": [0.0, 0.0, 0.2],
    "wind_speed_10m": [1.0, 1.2, 1.1],
    "wind_direction_10m": [200, 210, 220],
}}
AIR = {"hourly": {
    "time": ["2026-11-20T00:00", "2026-11-20T01:00", "2026-11-20T02:00"],
    "uv_index": [0, 0, 0], "us_aqi": [150, 160, 155],
    "pm2_5": [60.0, 65.0, 62.0], "pm10": [90.0, 95.0, 92.0],
}}


def test_parse_history_matches_raw_schema():
    df = backfill.parse_history(WEATHER, AIR)
    assert list(df.columns) == ["city", "ts"] + sources.RAW_COLUMNS + ["ow_ok", "aq_ok", "om_ok"]
    assert len(df) == 3
    assert str(df["ts"].dt.tz) == "UTC"
    assert df["om_us_aqi"].iloc[1] == 160.0
    assert pd.isna(df["om_temp_c"].iloc[2])
    assert pd.isna(df["ow_temp_c"].iloc[0])
    assert (df["om_ok"] == 1).all() and (df["ow_ok"] == 0).all() and (df["aq_ok"] == 0).all()
    assert all(df[c].dtype == "float64" for c in sources.RAW_COLUMNS)


def test_keep_missing_hours_skips_existing_and_future():
    df = backfill.parse_history(WEATHER, AIR)
    existing = pd.Series(pd.to_datetime(["2026-11-20T01:00"], utc=True))
    now = datetime(2026, 11, 20, 1, 30, tzinfo=timezone.utc)
    out = backfill.keep_missing_hours(df, existing, now)
    # 00:00 is kept; 01:00 exists; 02:00 is in the future
    assert list(out["ts"]) == [pd.Timestamp("2026-11-20 00:00", tz="UTC")]


def test_existing_hour_gets_missing_openmeteo_values_but_keeps_live_ones():
    history = backfill.parse_history(WEATHER, AIR)
    raw = history.iloc[[0, 1]].copy()
    raw.loc[0, "om_us_aqi"] = float("nan")       # live air call failed at 00:00
    raw.loc[0, "ow_temp_c"] = 11.0                # a live OpenWeather value
    raw.loc[1, "om_us_aqi"] = 999.0               # a live value that must not change
    now = datetime(2026, 11, 20, 3, 0, tzinfo=timezone.utc)
    new_rows, filled = backfill.rows_to_write(history, raw, now)
    assert list(new_rows["ts"]) == [pd.Timestamp("2026-11-20 02:00", tz="UTC")]
    assert len(filled) == 1
    row = filled.iloc[0]
    assert row["om_us_aqi"] == 150.0 and row["ow_temp_c"] == 11.0


def test_fetch_chunk_keeps_weather_when_air_fails(monkeypatch):
    from datetime import date

    def fake(url, params, **kw):
        if "air-quality" in url:
            raise RuntimeError("HTTP 429")
        return WEATHER

    monkeypatch.setattr(backfill, "get_json", fake)
    df, failed = backfill.fetch_chunk(date(2026, 11, 20), date(2026, 11, 20))
    assert failed == ["air"]
    assert df["om_temp_c"].notna().any() and df["om_us_aqi"].isna().all()
