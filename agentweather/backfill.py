"""Backfill and gap-fill hourly history from Open-Meteo (free, no key).

Why: the live table has holes (skipped runs, API or Hopsworks outages), and training
needs a long history. This does two things with Open-Meteo history:
  1. adds every hour that is missing from the table, and
  2. fills Open-Meteo values that are empty in hours that DO exist (for example an hour
     where the live Open-Meteo call failed). A value that is already there is never
     overwritten, so live readings are kept.

Backfilled rows are recognisable by the flags: om_ok=1, ow_ok=0, aq_ok=0.

Examples:
  python -m agentweather.backfill --days 3 --dry-run        # fetch, print, no write
  python -m agentweather.backfill --start 2025-01-01        # long history, writes
  python -m agentweather.backfill --days 3                  # daily gap-heal
"""
import argparse
import logging
import os
import sys
from datetime import date, datetime, timedelta, timezone

import pandas as pd
from dotenv import load_dotenv

from . import config
from .http import get_json
from .sources import RAW_COLUMNS

log = logging.getLogger("agentweather.backfill")

CHUNK_DAYS = 30          # small requests are faster and more reliable
FETCH_TIMEOUT_S = 90     # Open-Meteo can be slow for history
FETCH_ATTEMPTS = 5
FETCH_BACKOFF_S = 10
FLUSH_ROWS = 2000        # each Hopsworks insert has a fixed cost, so write in big batches

WEATHER_MAP = {
    "temperature_2m": "om_temp_c",
    "relative_humidity_2m": "om_humidity_pct",
    "precipitation": "om_precip_mm",
    "wind_speed_10m": "om_wind_speed_ms",
    "wind_direction_10m": "om_wind_deg",
}
AIR_MAP = {
    "uv_index": "om_uv_index",
    "us_aqi": "om_us_aqi",
    "pm2_5": "om_pm2_5",
    "pm10": "om_pm10",
}


def _hourly_frame(payload: dict, mapping: dict) -> pd.DataFrame:
    """Turn an Open-Meteo 'hourly' block into a DataFrame indexed by UTC hour."""
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    data = {"ts": pd.to_datetime(times, utc=True)}
    for api_name, col in mapping.items():
        values = hourly.get(api_name)
        data[col] = pd.Series(values if values is not None else [None] * len(times),
                              dtype="float64")
    return pd.DataFrame(data)


def parse_history(weather: dict, air: dict) -> pd.DataFrame:
    """Combine weather + air-quality payloads into rows with the raw-table schema."""
    w = _hourly_frame(weather, WEATHER_MAP)
    a = _hourly_frame(air, AIR_MAP)
    df = w.merge(a, on="ts", how="outer").sort_values("ts").reset_index(drop=True)

    for col in RAW_COLUMNS:
        if col not in df.columns:
            df[col] = float("nan")
    df[RAW_COLUMNS] = df[RAW_COLUMNS].astype("float64")
    df["ow_ok"] = 0
    df["aq_ok"] = 0
    df["om_ok"] = 1
    for col in ("ow_ok", "aq_ok", "om_ok"):
        df[col] = df[col].astype("int64")
    df.insert(0, "city", config.CITY.name)
    return df[["city", "ts"] + RAW_COLUMNS + ["ow_ok", "aq_ok", "om_ok"]]


def iter_chunks(start: date, end: date):
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=CHUNK_DAYS - 1), end)
        yield cursor, chunk_end
        cursor = chunk_end + timedelta(days=1)


OM_COLS = list(WEATHER_MAP.values()) + list(AIR_MAP.values())


def fetch_chunk(first: date, last: date) -> tuple[pd.DataFrame, list[str]]:
    """Fetch one date range (hourly, UTC). Returns the rows and the parts that failed.

    Weather and air quality are separate services; if one fails, the other is still used.
    Raises only when both fail.
    """
    loc = {"latitude": config.CITY.lat, "longitude": config.CITY.lon,
           "timezone": "UTC", "start_date": first.isoformat(), "end_date": last.isoformat()}
    slow = {"timeout": FETCH_TIMEOUT_S, "attempts": FETCH_ATTEMPTS, "backoff": FETCH_BACKOFF_S}
    calls = {
        "weather": ("https://historical-forecast-api.open-meteo.com/v1/forecast",
                    {**loc, "wind_speed_unit": "ms", "hourly": ",".join(WEATHER_MAP)}),
        "air": ("https://air-quality-api.open-meteo.com/v1/air-quality",
                {**loc, "hourly": ",".join(AIR_MAP)}),
    }
    got, failed = {}, []
    for part, (url, params) in calls.items():
        try:
            got[part] = get_json(url, params, **slow)
        except Exception as exc:  # noqa: BLE001
            log.error("%s to %s: Open-Meteo %s failed: %s", first, last, part, exc)
            failed.append(part)
    if len(failed) == len(calls):
        raise RuntimeError("Open-Meteo weather and air both failed")
    return parse_history(got.get("weather", {}), got.get("air", {})), failed


def keep_missing_hours(history: pd.DataFrame, existing_ts: pd.Series,
                       now: datetime | None = None) -> pd.DataFrame:
    """Drop hours that already exist, hours in the future, and rows with no data at all."""
    now = pd.Timestamp(now or datetime.now(timezone.utc)).floor("h")
    out = history[~history["ts"].isin(pd.to_datetime(existing_ts, utc=True))]
    out = out[out["ts"] <= now]
    has_data = out[[c for c in RAW_COLUMNS if c.startswith("om_")]].notna().any(axis=1)
    return out[has_data].reset_index(drop=True)


def _feature_group():
    from .hopsworks_login import login, no_statistics

    fs = login().get_feature_store()
    return no_statistics(fs.get_or_create_feature_group(
        name=config.RAW_FG_NAME, version=config.RAW_FG_VERSION,
        description="Raw hourly readings per source (OpenWeather, AQICN, Open-Meteo).",
        primary_key=["city", "ts"], event_time="ts", online_enabled=False,
        statistics_config=False,
    ))


def read_raw(fg) -> pd.DataFrame:
    """All existing raw rows, or an empty frame for a new table."""
    try:
        from .hopsworks_login import read_with_retry

        raw = read_with_retry(fg)
        raw["ts"] = pd.to_datetime(raw["ts"], utc=True)
        return raw
    except Exception as exc:  # noqa: BLE001 - empty table or first run
        log.warning("Could not read existing rows (%s); treating table as empty.",
                    type(exc).__name__)
        return pd.DataFrame({"ts": pd.Series([], dtype="datetime64[ns, UTC]")})


def rows_to_write(history: pd.DataFrame, raw: pd.DataFrame,
                  now: datetime | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(new hours to add, existing hours whose empty Open-Meteo values can be filled)."""
    from .ow_history import merge_missing

    new_rows = keep_missing_hours(history, raw["ts"], now)
    filled = (merge_missing(raw, history, OM_COLS)
              if len(raw) and set(OM_COLS) <= set(raw.columns) else raw.iloc[0:0])
    return new_rows, filled


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", help="first day, YYYY-MM-DD")
    parser.add_argument("--days", type=int, help="or: how many past days to check")
    parser.add_argument("--dry-run", action="store_true",
                        help="fetch and summarise, do not touch Hopsworks")
    args = parser.parse_args()
    if not args.start and not args.days:
        parser.error("give --start YYYY-MM-DD or --days N")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv()

    end = datetime.now(timezone.utc).date()
    start = date.fromisoformat(args.start) if args.start else end - timedelta(days=args.days)

    if args.dry_run:
        first, last = next(iter_chunks(start, end))
        history, _ = fetch_chunk(first, last)
        log.info("Dry run: %d hours from %s to %s", len(history),
                 history["ts"].min(), history["ts"].max())
        print(history.head(3).T.to_string())
        return 0

    from .ingest import _insert_with_retry

    fg = _feature_group()
    raw = read_raw(fg)
    log.info("Read %d existing raw rows.", len(raw))
    buffer: list[pd.DataFrame] = []
    buffered = inserted = 0
    failed: list[str] = []

    def flush() -> None:
        nonlocal buffer, buffered, inserted
        if not buffer:
            return
        batch = pd.concat(buffer, ignore_index=True).drop_duplicates(["city", "ts"], keep="last")
        _insert_with_retry(fg, batch)
        inserted += len(batch)
        log.info("Inserted %d rows (total %d)", len(batch), inserted)
        buffer, buffered = [], 0

    for first, last in iter_chunks(start, end):
        try:
            history, partial = fetch_chunk(first, last)
        except Exception as exc:  # noqa: BLE001 - skip a bad chunk, keep the rest
            log.error("Chunk %s to %s failed: %s", first, last, exc)
            failed.append(f"{first}..{last}")
            continue
        if partial:
            failed.append(f"{first}..{last} ({'+'.join(partial)} only partly)")
        new_rows, filled = rows_to_write(history, raw)
        log.info("%s to %s: %d new hours, %d existing hours get missing Open-Meteo values",
                 first, last, len(new_rows), len(filled))
        for part in (new_rows, filled):
            if len(part):
                buffer.append(part)
                buffered += len(part)
        if buffered >= FLUSH_ROWS:
            flush()
    flush()

    log.info("Done. Inserted %d rows. Failed chunks: %s", inserted, failed or "none")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
