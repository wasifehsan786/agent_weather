"""The work of each agent; graph.py runs them as one LangGraph graph (hourly, after the
feature pipeline).

  Forecast Agent -> Forecast Ledger -> Alert Agent -> alerts
                                    -> Weather Report Agent (daily / after a new alert)
  Drift Agent (daily): data drift + model drift -> drift log -> alert team / retrain
  and every LLM call -> agent call log (+ failure log)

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


def log_frame(calls) -> pd.DataFrame:
    df = calls.frame()
    if df.empty:
        return df
    df = df.copy()
    df.insert(0, "call_id", [uuid.uuid4().hex for _ in range(len(df))])
    df["latency_ms"] = df["latency_ms"].astype("int64")
    return df


def run_alerts(fs, now, calls, ledger, current, shared):
    """Alert Agent. ledger: recent ledger rows; current: this run's forecasts (always used,
    the ledger read can fail); shared: the state saved by the previous run."""
    from . import alerts, state
    from .forecast import forecasts_only

    rows_in = forecasts_only(ledger)
    if current is not None and len(current):
        rows_in = pd.concat([rows_in, current], ignore_index=True)
    window = alerts.next_24h(rows_in, now)
    hazards = alerts.evaluate(window)
    prev = state.previous_alerts(shared, now)
    texts, source, reused = alerts.write_texts(hazards, calls, config.CITY.name, prev)
    rows = alerts.build_rows(hazards, texts, source, config.CITY.name, now, prev, reused)
    log.info("Alert Agent: %d forecast hours checked, %d hazards, text from %s%s.",
             window["target_ts"].nunique() if len(window) else 0, len(hazards), source,
             " (reused from the last run)" if reused else "")
    for r in rows.itertuples():
        log.info("ALERT %-9s %-32s %s %.1f%s", r.level.upper(), r.hazard, r.metric, r.value,
                 " (NEW)" if r.is_new else "")
    # Save to the alerts table only when the alerts changed; every hour's alerts are also in
    # the shared-state row of the Forecast Ledger, so no history is lost.
    changed = prev is None or prev["signature"].iloc[0] != alerts.signature(hazards)
    if len(rows) and changed:
        write_table(fs, (alerts.ALERTS_FG_NAME, alerts.ALERTS_FG_VERSION), rows,
                    ["city", "issued_ts", "metric", "kind"], "issued_ts",
                    "Alert Agent output: hazards from fixed rules with texts for three "
                    "audiences.")
    return rows, window


def report_reason(now, alert_rows, shared):
    """'daily', 'new_alert' or None (also used by the graph to route)."""
    from . import report, state

    last = state.ts(shared, "last_report")
    previous = pd.DataFrame({"issued_ts": [last]}) if last is not None else None
    new_alert = alert_rows is not None and len(alert_rows) and \
        bool(alert_rows["is_new"].astype(int).any())
    return report.due(now, previous, bool(new_alert))


def run_report(fs, now, calls, window, alert_rows, reason):
    """Weather Report Agent: writes one report (the graph only calls it when one is due)."""
    from . import report

    f = report.facts(window, alert_rows, config.CITY.name)
    text, source = report.write(f, reason, calls)
    row = report.build_row(text, source, reason, f, config.CITY.name, now)
    write_table(fs, (report.REPORTS_FG_NAME, report.REPORTS_FG_VERSION), row,
                ["city", "issued_ts"], "issued_ts",
                "Weather Report Agent: news-style reports (daily and after new alerts).")
    log.info("Weather Report Agent (%s, text from %s): %s", reason, source, text["headline"])
    return row


def drift_due(now, shared) -> bool:
    from . import drift, state

    return drift.due(now, state.ts(shared, "last_drift_check"))


def run_drift(project, fs, now, shared):
    """Drift Agent (the graph calls it once a day). Writes the drift log and
    drift_action.json for the workflow. Returns (rows, action)."""
    import json

    from . import drift, state
    from .feature_pipeline import FEATURES_FG_NAME, FEATURES_FG_VERSION
    from .forecast import LEDGER_FG_NAME, LEDGER_FG_VERSION, forecasts_only, models_in_use
    from .hopsworks_login import read_with_retry

    last_retrain = state.ts(shared, "last_retrain")
    feats = read_with_retry(fs.get_feature_group(FEATURES_FG_NAME,
                                                 version=FEATURES_FG_VERSION))
    ledger = forecasts_only(read_since(fs, (LEDGER_FG_NAME, LEDGER_FG_VERSION), "base_ts",
                                       now - pd.Timedelta(days=drift.LIVE_DAYS + 2)))
    usual = {}
    for metric, handle in models_in_use(project.get_model_registry(),
                                        drift.MODEL_METRICS).items():
        val = (getattr(handle, "training_metrics", None) or {}).get("val_rmse")
        if val:
            usual[metric] = float(val)
    checks = drift.data_drift(feats, now)
    if len(ledger):
        checks += drift.model_drift(ledger, feats, usual, now)
    rows, action = drift.decide(checks, last_retrain, now)
    rows["samples"] = rows["samples"].astype("int64")
    rows["drifted"] = rows["drifted"].astype("int64")
    write_table(fs, (drift.DRIFT_FG_NAME, drift.DRIFT_FG_VERSION), rows,
                ["ts", "metric", "drift_type"], "ts",
                "Drift log: every drift check with its score, threshold and action.")
    for r in rows.itertuples():
        log.info("DRIFT %-5s %-14s score %6.3f (threshold %s, %d hours)%s", r.drift_type,
                 r.metric, r.score, r.threshold, r.samples,
                 "  -> " + r.action if r.drifted else "")
    with open("drift_action.json", "w", encoding="utf-8") as fh:
        json.dump(action, fh)
    return rows, action


def write_call_logs(fs, calls) -> None:
    logs = log_frame(calls)
    if len(logs):
        write_table(fs, CALL_LOG_FG, logs, ["call_id"], "ts",
                    "Every LLM call: prompt, response, latency and status.")
        fails = logs[logs["status"] != "ok"]
        if len(fails):
            write_table(fs, FAILURE_LOG_FG, fails, ["call_id"], "ts",
                        "LLM calls that failed (error, timeout, invalid or empty answer).")
        log.info("Logged %d LLM calls (%d failed).", len(logs), len(fails))


def main() -> int:
    from .graph import main as graph_main

    return graph_main()


if __name__ == "__main__":
    sys.exit(main())
