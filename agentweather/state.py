"""The agents' shared state, saved in the Forecast Ledger between runs.

At the end of every graph run one ledger row (metric "_agent_state") stores what the next
run needs to know:
  alerts      - the last alerts: signature, who wrote the text, levels and texts
  last_report - when the Weather Report Agent last wrote a report
  last_drift_check / last_retrain - when the Drift Agent last ran / asked for training
At the start of the next run the newest such row is read back.
"""
import json

import pandas as pd

from .forecast import LEDGER_COLUMNS, STATE_METRIC

PREVIOUS_ALERTS_WITHIN = pd.Timedelta(minutes=90)   # older alerts are not "the last run"


def load(ledger: pd.DataFrame) -> dict:
    if ledger is None or ledger.empty or "metric" not in ledger:
        return {}
    rows = ledger[ledger["metric"] == STATE_METRIC]
    if rows.empty:
        return {}
    rows = rows.assign(issued_ts=pd.to_datetime(rows["issued_ts"], utc=True))
    try:
        return json.loads(rows.sort_values("issued_ts").iloc[-1]["state_json"]) or {}
    except (TypeError, ValueError):
        return {}


def ts(state: dict, key: str) -> pd.Timestamp | None:
    v = state.get(key)
    return pd.Timestamp(v) if v else None


def previous_alerts(state: dict, now: pd.Timestamp) -> pd.DataFrame | None:
    """The last run's alerts in the shape the Alert Agent uses, if they are recent."""
    a = state.get("alerts")
    if not a or not a.get("rows"):
        return None
    if now - pd.Timestamp(a["issued_ts"]) > PREVIOUS_ALERTS_WITHIN:
        return None
    df = pd.DataFrame(a["rows"])
    df["signature"] = a["signature"]
    df["text_source"] = a["text_source"]
    return df


def alerts_state(rows: pd.DataFrame, now: pd.Timestamp) -> dict:
    if rows is None or rows.empty:
        return {"issued_ts": now.isoformat(), "signature": "", "text_source": "none",
                "rows": []}
    keep = ["metric", "kind", "level", "general_public", "sensitive_groups",
            "outdoor_workers"]
    return {"issued_ts": now.isoformat(), "signature": rows["signature"].iloc[0],
            "text_source": rows["text_source"].iloc[0],
            "rows": rows[keep].to_dict("records")}


def to_row(state: dict, city: str, now: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame([{
        "city": city, "base_ts": now, "metric": STATE_METRIC, "target_ts": now, "value": 0.0,
        "model_family": "graph", "model_version": 0, "issued_ts": now, "stale": 0,
        "horizon_h": 0, "state_json": json.dumps(state, default=str)}])[LEDGER_COLUMNS]
