"""Forecast Agent: newest features + model in use -> 24 h ahead forecast -> Forecast Ledger.

Runs every hour after the feature pipeline. For each metric it:
  1. takes the newest hour whose features are complete for that metric's model,
  2. loads the model in use (newest registered version), from a local cache when possible,
  3. forecasts the value 24 h after that hour,
and writes one ledger row per metric. Wind direction is rebuilt from its sin/cos forecasts.

The ledger key is (city, base hour, metric): running twice for the same hour updates the row
instead of adding a duplicate. Forecasts made in the last 24 hours together cover every one of
the next 24 hours, which is the 24-hour outlook the dashboard shows.

  python -m agentweather.forecast            # forecast and write the ledger
  python -m agentweather.forecast --versions # print the model versions in use (for caching)
"""
import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from . import config

log = logging.getLogger("agentweather.forecast")

LEDGER_FG_NAME = "forecast_ledger"
LEDGER_FG_VERSION = 2   # v2 adds state_json: the agents' shared state is saved here too
STATE_METRIC = "_agent_state"   # ledger rows with this metric hold the shared state
HORIZON_H = 24
LOOKBACK_H = 48          # how far back to look for the newest complete feature row
STALE_AFTER_H = 3        # a base hour older than this is flagged in the ledger
CACHE = Path(os.environ.get("AW_MODEL_CACHE", ".model_cache"))


def models_in_use(mr, metrics) -> dict:
    """{metric: registry model handle} for the newest version of each metric's model."""
    from .train import latest_model

    out = {}
    for metric in metrics:
        m = latest_model(mr, metric)
        if m is None:
            log.warning("No registered model for %s.", metric)
        else:
            out[metric] = m
    return out


def load_model(handle) -> tuple:
    """(family, model, feature columns), downloading only if this version is not cached."""
    folder = CACHE / handle.name / f"v{handle.version}"
    if not (folder / "model.joblib").exists():
        folder.mkdir(parents=True, exist_ok=True)
        handle.download(local_path=str(folder))
        # some client versions put the files one level deeper
        nested = list(folder.rglob("model.joblib"))
        if nested and nested[0].parent != folder:
            for f in nested[0].parent.iterdir():
                f.rename(folder / f.name)
    import joblib  # only here: other jobs import this module's table names without scikit-learn

    family = (getattr(handle, "description", "") or "unknown").split()[0]
    model = joblib.load(folder / "model.joblib")
    cols = json.loads((folder / "columns.json").read_text())
    return family, model, cols


def newest_complete(feats: pd.DataFrame, cols: list[str]) -> pd.Series | None:
    """The newest row that has every column the model needs."""
    ok = feats.dropna(subset=cols)
    return None if ok.empty else ok.sort_values("ts").iloc[-1]


def wind_deg(sin_v: float, cos_v: float) -> float:
    return (math.degrees(math.atan2(sin_v, cos_v)) + 360.0) % 360.0


def make_forecasts(feats: pd.DataFrame, loaded: dict, versions: dict,
                   now: pd.Timestamp) -> pd.DataFrame:
    """One ledger row per metric. loaded: {metric: (family, model, cols)}."""
    from .train import predict

    feats = feats.copy()
    feats["ts"] = pd.to_datetime(feats["ts"], utc=True)
    rows = []
    for metric, (family, model, cols) in loaded.items():
        base = newest_complete(feats, cols)
        if base is None:
            log.warning("No complete feature row for %s in the last %d h.", metric, LOOKBACK_H)
            continue
        value = float(predict(model, base[cols].to_frame().T.astype("float64"), metric)[0])
        rows.append({"metric": metric, "value": value, "model_family": family,
                     "model_version": int(versions[metric]), "base_ts": base["ts"]})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    by = out.set_index("metric")
    if {"wind_sin", "wind_cos"} <= set(by.index):
        s, c = by.loc["wind_sin"], by.loc["wind_cos"]
        out = pd.concat([out, pd.DataFrame([{
            "metric": "wind_deg", "value": wind_deg(s["value"], c["value"]),
            "model_family": "derived", "model_version": 0,
            "base_ts": min(s["base_ts"], c["base_ts"])}])], ignore_index=True)
    out["city"] = config.CITY.name
    out["target_ts"] = out["base_ts"] + pd.Timedelta(hours=HORIZON_H)
    out["issued_ts"] = now
    age_h = (now - out["base_ts"]).dt.total_seconds() / 3600
    out["stale"] = (age_h > STALE_AFTER_H).astype("int64")
    out["horizon_h"] = HORIZON_H
    out["state_json"] = ""
    return out[LEDGER_COLUMNS]


LEDGER_COLUMNS = ["city", "base_ts", "metric", "target_ts", "value", "model_family",
                  "model_version", "issued_ts", "stale", "horizon_h", "state_json"]


def forecasts_only(ledger: pd.DataFrame) -> pd.DataFrame:
    """The ledger without the shared-state rows."""
    if ledger is None or ledger.empty or "metric" not in ledger:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    return ledger[ledger["metric"] != STATE_METRIC]


def migrate_ledger(fs) -> int:
    """Copy the v1 ledger (no state_json column) into v2 once. Returns rows copied."""
    from .hopsworks_login import read_with_retry

    try:
        old = fs.get_feature_group(LEDGER_FG_NAME, version=1)
    except Exception:  # noqa: BLE001 - nothing to migrate
        return 0
    if old is None:
        return 0
    rows = read_with_retry(old)
    if rows.empty:
        return 0
    rows = rows.copy()
    rows["state_json"] = ""
    write_ledger(fs, rows[LEDGER_COLUMNS])
    log.info("Copied %d rows from forecast_ledger v1 to v%d.", len(rows), LEDGER_FG_VERSION)
    return len(rows)


def read_recent_features(fs, now: pd.Timestamp) -> pd.DataFrame:
    from .feature_pipeline import FEATURES_FG_NAME, FEATURES_FG_VERSION
    from .hopsworks_login import read_with_retry

    fg = fs.get_feature_group(FEATURES_FG_NAME, version=FEATURES_FG_VERSION)
    since = now - pd.Timedelta(hours=LOOKBACK_H)
    return read_with_retry(fg.filter(fg.ts >= since.to_pydatetime()))


def write_ledger(fs, rows: pd.DataFrame) -> None:
    from .hopsworks_login import no_statistics
    from .ingest import _insert_with_retry

    fg = no_statistics(fs.get_or_create_feature_group(
        name=LEDGER_FG_NAME, version=LEDGER_FG_VERSION,
        description="Forecast Ledger: every 24 h ahead forecast (time, metric, value, model), "
                    "plus one _agent_state row per run with the agents' shared state.",
        primary_key=["city", "base_ts", "metric"], event_time="base_ts",
        online_enabled=False, statistics_config=False,
    ))
    _insert_with_retry(fg, rows)


def run(project, now: pd.Timestamp | None = None, save: bool = True) -> pd.DataFrame:
    """The Forecast Agent's work; returns the ledger rows (also used by the other agents).

    save=False leaves writing to the caller: the graph saves these rows together with the
    shared state in ONE ledger write (each Hopsworks write costs minutes)."""
    from .train import METRICS

    now = now or pd.Timestamp.now(tz="UTC").floor("s")
    fs = project.get_feature_store()
    handles = models_in_use(project.get_model_registry(), METRICS)
    loaded = {m: load_model(h) for m, h in handles.items()}
    feats = read_recent_features(fs, now)
    log.info("Read %d recent feature rows (newest %s).", len(feats), feats["ts"].max())
    rows = make_forecasts(feats, loaded, {m: h.version for m, h in handles.items()}, now)
    if rows.empty:
        raise RuntimeError("No forecast could be made.")
    if save:
        write_ledger(fs, rows)
    for r in rows.itertuples():
        log.info("forecast %-14s %8.3f for %s (%s v%d%s)", r.metric, r.value, r.target_ts,
                 r.model_family, r.model_version, ", STALE" if r.stale else "")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--versions", action="store_true",
                        help="print the model versions in use and exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        stream=sys.stderr)
    load_dotenv()

    from .hopsworks_login import login
    from .train import METRICS

    project = login()
    if args.versions:
        handles = models_in_use(project.get_model_registry(), METRICS)
        print(json.dumps({m: h.version for m, h in sorted(handles.items())}))
        return 0
    run(project)
    return 0


if __name__ == "__main__":
    sys.exit(main())
