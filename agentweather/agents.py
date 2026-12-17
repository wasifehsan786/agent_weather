"""Run the agents once (hourly, after the feature pipeline).

  Forecast Agent -> Forecast Ledger -> Alert Agent -> alerts, agent call log, failure log

  python -m agentweather.agents
"""
import logging
import sys
import uuid

import pandas as pd
from dotenv import load_dotenv

from . import config

log = logging.getLogger("agentweather.agents")

CALL_LOG_FG = ("agent_call_log", 1)
FAILURE_LOG_FG = ("agent_failure_log", 1)
PREVIOUS_WITHIN = pd.Timedelta(minutes=90)   # an older alert run is not "the previous run"


def write_table(fs, name_version, df, primary_key, event_time, description):
    from .hopsworks_login import no_statistics
    from .ingest import _insert_with_retry

    name, version = name_version
    fg = no_statistics(fs.get_or_create_feature_group(
        name=name, version=version, description=description, primary_key=primary_key,
        event_time=event_time, online_enabled=False, statistics_config=False))
    _insert_with_retry(fg, df)


def read_since(fs, name_version, column, since):
    """Rows with column >= since, or an empty frame if the table does not exist yet."""
    from .hopsworks_login import read_with_retry

    try:
        fg = fs.get_feature_group(name_version[0], version=name_version[1])
        if fg is None:
            return pd.DataFrame()
        return read_with_retry(fg.filter(getattr(fg, column) >= since.to_pydatetime()))
    except Exception as exc:  # noqa: BLE001 - first run: the table does not exist yet
        log.info("No rows from %s (%s).", name_version[0], type(exc).__name__)
        return pd.DataFrame()


def previous_alerts(alerts: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame | None:
    if alerts is None or alerts.empty:
        return None
    alerts = alerts.copy()
    alerts["issued_ts"] = pd.to_datetime(alerts["issued_ts"], utc=True)
    last = alerts["issued_ts"].max()
    if now - last > PREVIOUS_WITHIN:
        return None
    return alerts[alerts["issued_ts"] == last]


def log_frame(calls) -> pd.DataFrame:
    df = calls.frame()
    if df.empty:
        return df
    df = df.copy()
    df.insert(0, "call_id", [uuid.uuid4().hex for _ in range(len(df))])
    df["latency_ms"] = df["latency_ms"].astype("int64")
    return df


def run_alerts(fs, now, calls, current=None):
    """current: this run's forecast rows, always included (the ledger read can fail)."""
    from . import alerts
    from .forecast import LEDGER_FG_NAME, LEDGER_FG_VERSION

    ledger = read_since(fs, (LEDGER_FG_NAME, LEDGER_FG_VERSION), "base_ts",
                        now - pd.Timedelta(hours=30))
    if current is not None and len(current):
        ledger = pd.concat([ledger, current], ignore_index=True)
    window = alerts.next_24h(ledger, now)
    hazards = alerts.evaluate(window)
    prev = previous_alerts(read_since(fs, (alerts.ALERTS_FG_NAME, alerts.ALERTS_FG_VERSION),
                                      "issued_ts", now - pd.Timedelta(hours=3)), now)
    texts, source, reused = alerts.write_texts(hazards, calls, config.CITY.name, prev)
    rows = alerts.build_rows(hazards, texts, source, config.CITY.name, now, prev, reused)
    log.info("Alert Agent: %d forecast hours checked, %d hazards, text from %s%s.",
             window["target_ts"].nunique() if len(window) else 0, len(hazards), source,
             " (reused from the last run)" if reused else "")
    for r in rows.itertuples():
        log.info("ALERT %-9s %-32s %s %.1f%s", r.level.upper(), r.hazard, r.metric, r.value,
                 " (NEW)" if r.is_new else "")
    if len(rows):
        write_table(fs, (alerts.ALERTS_FG_NAME, alerts.ALERTS_FG_VERSION), rows,
                    ["city", "issued_ts", "metric", "kind"], "issued_ts",
                    "Alert Agent output: hazards from fixed rules with texts for three "
                    "audiences.")
    return rows


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv()

    from . import forecast
    from .hopsworks_login import login
    from .llm import CallLog

    now = pd.Timestamp.now(tz="UTC").floor("s")
    project = login()
    fs = project.get_feature_store()
    calls = CallLog()
    failed = False

    rows = forecast.run(project, now)
    try:
        run_alerts(fs, now, calls, rows)
    except Exception:  # noqa: BLE001 - still write the call log below
        log.exception("Alert Agent failed.")
        failed = True

    logs = log_frame(calls)
    if len(logs):
        write_table(fs, CALL_LOG_FG, logs, ["call_id"], "ts",
                    "Every LLM call: prompt, response, latency and status.")
        fails = logs[logs["status"] != "ok"]
        if len(fails):
            write_table(fs, FAILURE_LOG_FG, fails, ["call_id"], "ts",
                        "LLM calls that failed (error, timeout, invalid or empty answer).")
        log.info("Logged %d LLM calls (%d failed).", len(logs), len(fails))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
