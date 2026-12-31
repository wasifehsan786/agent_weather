"""Numbers for the final report, computed from the stored data (so anyone can re-run them).

Section "data" (report sections 1 and 2):
  * how many hours are stored, how many came from the live hourly run and how many from
    the Open-Meteo history backfill,
  * how often each live source worked, and how many live hours are missing,
  * how much each source agrees with the others on the same hours,
  * per metric: how many hours had no value after fusion, how many were filled by
    imputation (gaps of at most MAX_GAP_H hours) and how many were left empty.

Section "models" (report section 3): every registered model version per metric.

Run:  python -m agentweather.report_stats          (writes report_output/data_stats.json)
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from . import config, features

log = logging.getLogger("agentweather.report_stats")

SOURCE_NAMES = {"ow": "OpenWeather", "aq": "AQICN", "om": "Open-Meteo"}

# Same quantity measured by two sources (compared on live hours where both have a value).
PAIRS = {
    "temperature (degC)": ("ow_temp_c", "om_temp_c"),
    "humidity (%)": ("ow_humidity_pct", "om_humidity_pct"),
    "wind speed (m/s)": ("ow_wind_speed_ms", "om_wind_speed_ms"),
    "rain (mm/h)": ("ow_rain_1h_mm", "om_precip_mm"),
    "AQI (AQICN vs Open-Meteo US AQI)": ("aq_aqi", "om_us_aqi"),
    "PM2.5 (OpenWeather vs Open-Meteo)": ("ow_pm2_5", "om_pm2_5"),
}


def _r(x, nd=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def _prep(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.floor("h")
    df = df.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
    for p in SOURCE_NAMES:
        col = f"{p}_ok"
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int) \
            if col in df else 0
    # A live row has at least one live API call that worked for OpenWeather or AQICN.
    # Backfilled rows are om_ok=1, ow_ok=0, aq_ok=0 (see backfill.py).
    df["live"] = (df["ow_ok"] == 1) | (df["aq_ok"] == 1)
    return df


def coverage(df: pd.DataFrame) -> dict:
    live = df[df["live"]]
    out = {
        "rows_total": int(len(df)),
        "first_hour": str(df["ts"].min()),
        "last_hour": str(df["ts"].max()),
        "rows_backfilled": int((~df["live"]).sum()),
        "rows_live": int(len(live)),
    }
    if len(live):
        first, last = live["ts"].min(), live["ts"].max()
        expected = int((last - first) / pd.Timedelta(hours=1)) + 1
        out.update({
            "live_first_hour": str(first),
            "live_last_hour": str(last),
            "live_hours_expected": expected,
            "live_hours_missing": expected - len(live),
            "live_hours_missing_pct": _r(100 * (expected - len(live)) / expected),
            "source_ok_pct": {SOURCE_NAMES[p]: _r(100 * live[f"{p}_ok"].mean())
                              for p in SOURCE_NAMES},
            "live_hours_missing_by_day": missing_by_day(live["ts"], first, last),
        })
    return out


def missing_by_day(live_ts: pd.Series, first, last) -> dict:
    """Days (UTC) on which live hours are missing, with how many hours."""
    all_hours = pd.date_range(first, last, freq="h", tz="UTC")
    missing = all_hours.difference(pd.DatetimeIndex(live_ts))
    counts = pd.Series(1, index=missing).groupby(missing.date).sum()
    return {str(day): int(n) for day, n in counts.items()}


def agreement(df: pd.DataFrame) -> dict:
    live = df[df["live"]]
    out = {}
    for name, (a, b) in PAIRS.items():
        if a not in live or b not in live:
            continue
        both = live[[a, b]].astype("float64").dropna()
        if len(both) < 2:
            continue
        diff = both[a] - both[b]
        out[name] = {
            "hours": int(len(both)),
            f"mean_{a}": _r(both[a].mean()),
            f"mean_{b}": _r(both[b].mean()),
            "mean_abs_diff": _r(diff.abs().mean()),
            "correlation": _r(both[a].corr(both[b]), 3),
        }
    return out


def fallback_use(df: pd.DataFrame) -> dict:
    """Live hours where the first-choice source was empty and the next one was used."""
    live = df[df["live"]]
    out = {}
    for metric, cols in features.PRIORITY.items():
        if len(cols) < 2 or cols[0] not in live:
            continue
        first_missing = live[cols[0]].isna()
        backup = live[cols[1:]].notna().any(axis=1) if all(c in live for c in cols[1:]) \
            else pd.Series(False, index=live.index)
        out[metric] = {"first_choice": cols[0],
                       "hours_used_backup": int((first_missing & backup).sum())}
    return out


def imputation(raw: pd.DataFrame) -> dict:
    """Run the real pipeline steps (grid -> fuse -> impute) and count what changed."""
    grid = features.to_grid(raw)
    fused = features.fuse(grid)
    filled, _ = features.impute(fused)
    per_metric = {}
    for m in features.BASE:
        empty = fused[m].isna()
        per_metric[m] = {
            "empty_after_fusion": int(empty.sum()),
            "filled_by_imputation": int((empty & filled[m].notna()).sum()),
            "left_empty_long_gap": int(filled[m].isna().sum()),
        }
    complete = filled[features.BASE].notna().all(axis=1)
    return {
        "grid_hours": int(len(grid)),
        "hours_missing_from_table": int(len(grid) - pd.to_datetime(raw["ts"], utc=True)
                                        .dt.floor("h").nunique()),
        "max_gap_filled_h": features.MAX_GAP_H,
        "per_metric": per_metric,
        "complete_hours": int(complete.sum()),
        "complete_hours_pct": _r(100 * complete.mean()),
    }


MODEL_METRICS = features.TARGET_METRICS + ["rain"]


def model_history(mr) -> dict:
    """Every registered version per metric: which family, its scores, and when it was saved.
    The newest version is the one in use (see forecast.models_in_use)."""
    out = {}
    for metric in MODEL_METRICS:
        try:
            versions = mr.get_models(f"aw_{metric}_24h") or []
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not list models for %s: %s", metric, type(exc).__name__)
            versions = []
        rows = []
        for v in sorted(versions, key=lambda v: v.version):
            m = getattr(v, "training_metrics", None) or {}
            created = getattr(v, "created", None)
            rows.append({
                "version": int(v.version),
                "family": (getattr(v, "description", "") or "").split(" ")[0],
                "created": str(pd.to_datetime(created, unit="ms", utc=True))
                if isinstance(created, (int, float)) else (str(created) if created else None),
                **{k: _r(m.get(k), 4) for k in ("val_rmse", "val_mae", "val_r2", "naive_rmse")},
            })
        out[metric] = {"versions": len(rows), "in_use": rows[-1] if rows else None,
                       "history": rows}
    return out


def data_stats(raw: pd.DataFrame) -> dict:
    df = _prep(raw)
    return {
        "city": config.CITY.name,
        "coverage": coverage(df),
        "agreement_live_hours": agreement(df),
        "fallback_use_live_hours": fallback_use(df),
        "imputation": imputation(raw),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="report_output")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv()

    from .hopsworks_login import login, read_with_retry

    project = login()
    fs = project.get_feature_store()
    raw = read_with_retry(fs.get_feature_group(config.RAW_FG_NAME, version=config.RAW_FG_VERSION))
    stats = data_stats(raw)
    stats["models"] = model_history(project.get_model_registry())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
