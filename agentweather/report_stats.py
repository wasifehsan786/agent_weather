"""Numbers for the final report, computed from the stored data (so anyone can re-run them).

Section "data" (report sections 1 and 2):
  * how many hours are stored, how many came from the live hourly run and how many from
    the Open-Meteo history backfill,
  * how often each live source worked, and how many live hours are missing,
  * how much each source agrees with the others on the same hours,
  * per metric: how many hours had no value after fusion, how many were filled by
    imputation (gaps of at most MAX_GAP_H hours) and how many were left empty.

Section "models" (report section 3): every registered model version per metric.
Section "agents" (report section 5): live forecast accuracy, alert quality (the alert rules
applied to the forecast and to what was then observed), LLM calls and failures, drift checks.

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

from . import alerts, config, drift, features, forecast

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


# ---------------------------------------------------------------- agents (report section 5)

def _naive_for(joined: pd.DataFrame, feats: pd.DataFrame) -> pd.Series:
    """The naive forecast for each ledger row: the observed value 24 h before the target."""
    f = feats.copy()
    f["ts"] = pd.to_datetime(f["ts"], utc=True)
    f = f.drop_duplicates("ts", keep="last").set_index("ts")
    if "precip_mm" in f:
        f["rain"] = (f["precip_mm"] >= drift.RAIN_THRESHOLD_MM).astype("float64")
    prev = joined["target_ts"] - pd.Timedelta(hours=24)
    return pd.Series([f.at[t, m] if t in f.index and m in f.columns else np.nan
                      for t, m in zip(prev, joined["metric"])], index=joined.index)


def live_accuracy(ledger: pd.DataFrame, feats: pd.DataFrame) -> dict:
    """Error of the real hourly forecasts (Forecast Ledger) against what was observed,
    next to the naive forecast on exactly the same hours."""
    led = forecast.forecasts_only(ledger)
    joined = drift.actuals_for(led, feats)
    if joined.empty:
        return {}
    joined["naive"] = _naive_for(joined, feats)
    joined = joined.dropna(subset=["naive"])
    out = {}
    for m, g in joined.groupby("metric"):
        err, nerr = g["value"] - g["actual"], g["naive"] - g["actual"]
        rmse, nrmse = float(np.sqrt((err ** 2).mean())), float(np.sqrt((nerr ** 2).mean()))
        out[m] = {"forecasts": int(len(g)), "rmse": _r(rmse, 3), "mae": _r(err.abs().mean(), 3),
                  "bias": _r(err.mean(), 3), "naive_rmse": _r(nrmse, 3),
                  "skill_pct": _r(100 * (1 - rmse / nrmse), 1) if nrmse else None}
    return out


def _observed(window: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    return drift.actuals_for(window, feats)


def alert_quality(ledger: pd.DataFrame, feats: pd.DataFrame) -> dict:
    """Apply the Alert Agent's fixed rules twice for every hourly run: once to the forecast
    window the agent saw (newest forecast for each of the next 24 hours, as alerts.next_24h
    builds it from the last 24 runs) and once to what was then observed in those hours.
    Counts hits, false alarms and misses per rule group (metric, max/min)."""
    led = forecast.forecasts_only(ledger).copy()
    if led.empty:
        return {}
    led["issued_ts"] = pd.to_datetime(led["issued_ts"], utc=True)
    rule_groups = sorted({(m, k) for m, k, *_ in alerts.RULES} | {("humidity_pct", "muggy")})
    counts = {g: {"hit": 0, "false_alarm": 0, "miss": 0, "quiet": 0, "same_level": 0}
              for g in rule_groups}
    aqi_levels = {}
    runs = 0
    for now in sorted(led["issued_ts"].unique()):
        now = pd.Timestamp(now)
        window = alerts.next_24h(led[led["issued_ts"] <= now], now)
        if window["target_ts"].nunique() < forecast.HORIZON_H:   # agent saw a partial window
            continue
        joined = _observed(window, feats)
        if joined["target_ts"].nunique() < forecast.HORIZON_H:   # not all 24 h observed yet
            continue
        runs += 1
        fc = {(h["metric"], h["kind"]): h["level"] for h in alerts.evaluate(joined)}
        obs = {(h["metric"], h["kind"]): h["level"]
               for h in alerts.evaluate(joined.assign(value=joined["actual"]))}
        for grp in rule_groups:
            f, o = grp in fc, grp in obs
            key = "hit" if f and o else "false_alarm" if f else "miss" if o else "quiet"
            counts[grp][key] += 1
            counts[grp]["same_level"] += int(f and o and fc[grp] == obs[grp])
        pair = (fc.get(("aqi", "max"), "none"), obs.get(("aqi", "max"), "none"))
        aqi_levels[pair] = aqi_levels.get(pair, 0) + 1
    groups = {}
    for (m, k), c in counts.items():
        if c["hit"] + c["false_alarm"] + c["miss"] == 0:
            continue
        fired, happened = c["hit"] + c["false_alarm"], c["hit"] + c["miss"]
        groups[f"{m} {k}"] = {**c,
                              "precision_pct": _r(100 * c["hit"] / fired) if fired else None,
                              "recall_pct": _r(100 * c["hit"] / happened) if happened else None}
    return {"runs_checked": runs, "rule_groups": groups,
            "aqi_level_forecast_vs_observed": {f"{a} -> {b}": n
                                               for (a, b), n in sorted(aqi_levels.items())},
            "rule_groups_never_triggered": [f"{m} {k}" for (m, k), c in counts.items()
                                            if c["hit"] + c["false_alarm"] + c["miss"] == 0]}


def alerts_issued(table: pd.DataFrame) -> dict:
    if table is None or table.empty:
        return {}
    t = table.copy()
    runs = t.drop_duplicates("issued_ts")
    src = runs["text_source"].value_counts().to_dict() if "text_source" in runs else {}
    return {"alert_rows": int(len(t)), "runs_with_alert_text": int(len(runs)),
            "first": str(pd.to_datetime(t["issued_ts"], utc=True).min()),
            "new_or_upgraded_alerts": int(t.get("is_new", pd.Series(dtype=int)).sum()),
            "by_hazard_and_level": t.groupby(["hazard", "level"]).size()
            .rename("rows").reset_index().to_dict("records"),
            "text_written_by_runs": {str(k): int(v) for k, v in src.items()},
            "runs_reusing_text": int(runs.get("reused", pd.Series(dtype=int)).sum())}


def reports_written(table: pd.DataFrame) -> dict:
    if table is None or table.empty:
        return {}
    src = table["text_source"].value_counts().to_dict() if "text_source" in table else {}
    return {"reports": int(len(table)),
            "first": str(pd.to_datetime(table["issued_ts"], utc=True).min()),
            "written_by": {str(k): int(v) for k, v in src.items()}}


def llm_calls(calls: pd.DataFrame, failures: pd.DataFrame) -> dict:
    if calls is None or calls.empty:
        return {}
    c = calls.copy()
    ok = c[c["status"] == "ok"]
    out = {"calls": int(len(c)), "ok": int(len(ok)),
           "failed": int((c["status"] != "ok").sum()),
           "failed_pct": _r(100 * (c["status"] != "ok").mean()),
           "first": str(pd.to_datetime(c["ts"], utc=True).min()),
           "by_agent": {}, "by_model": {}, "failure_reasons": {},
           "latency_ms_ok": {"median": _r(ok["latency_ms"].median(), 0),
                             "p95": _r(ok["latency_ms"].quantile(0.95), 0),
                             "max": _r(ok["latency_ms"].max(), 0)} if len(ok) else {},
           "failure_log_rows": int(len(failures)) if failures is not None else 0}
    for col, key in (("agent", "by_agent"), ("model", "by_model")):
        for name, g in c.groupby(col):
            out[key][str(name)] = {"calls": int(len(g)), "ok": int((g["status"] == "ok").sum()),
                                   "failed": int((g["status"] != "ok").sum())}
    c["day"] = pd.to_datetime(c["ts"], utc=True).dt.strftime("%Y-%m-%d")
    out["by_day"] = {d: {"calls": int(len(g)), "failed": int((g["status"] != "ok").sum()),
                         "failed_by_model": {str(m): int(n) for m, n in
                                             g[g["status"] != "ok"]["model"].value_counts()
                                             .items()}}
                     for d, g in c.groupby("day")}
    bad = c[c["status"] != "ok"].copy()
    if len(bad):
        bad["reason"] = bad["status"] + ": " + bad["error"].fillna("").str.extract(
            r"^(HTTP \d+|[A-Za-z]+Error|no answer within \d+ s|wrong number of alerts|"
            r"[a-z ]{0,40})", expand=False).fillna("").str.strip()
        out["failure_reasons"] = {str(k): int(v) for k, v in
                                  bad["reason"].value_counts().items()}
    return out


def drift_summary(table: pd.DataFrame) -> dict:
    if table is None or table.empty:
        return {}
    d = table.copy()
    d["ts"] = pd.to_datetime(d["ts"], utc=True)
    events = d[d["drifted"] == 1]
    latest = d[d["ts"] == d["ts"].max()]
    return {"checks": int(d["ts"].nunique()), "first": str(d["ts"].min()),
            "rows": int(len(d)), "events": int(len(events)),
            "checks_with_drift": int(events["ts"].nunique()),
            "retraining_requested": int((events.drop_duplicates("ts")["action"]
                                         .str.contains("retraining requested")
                                         & ~events.drop_duplicates("ts")["action"]
                                         .str.contains("already")).sum()),
            "events_by_metric": events.groupby(["drift_type", "metric"]).size()
            .rename("days").reset_index().to_dict("records"),
            "score_range_by_metric": d.groupby(["drift_type", "metric"])["score"]
            .agg(["min", "median", "max"]).round(3).reset_index().to_dict("records"),
            "latest_check": str(d["ts"].max()),
            "latest": latest[["drift_type", "metric", "score", "threshold", "drifted",
                              "samples"]].round(3).to_dict("records")}


def drift_shift(feats: pd.DataFrame, now: pd.Timestamp) -> dict:
    """What the data-drift check compares: the last 7 days against the same season in
    earlier years. Means and PSI per feature, so a drift score can be read as a real change."""
    if feats is None or feats.empty:
        return {}
    f = feats.copy()
    f["ts"] = pd.to_datetime(f["ts"], utc=True)
    live_start = now - pd.Timedelta(days=drift.LIVE_DAYS)
    live = f[f["ts"] >= live_start]
    ref = drift.seasonal_reference(f, live_start)
    out = {"live_from": str(live_start), "reference_hours": int(len(ref))}
    for c in drift.DATA_FEATURES:
        if c in f:
            out[c] = {"live_mean": _r(live[c].mean()), "reference_mean": _r(ref[c].mean()),
                      "live_p90": _r(live[c].quantile(0.9)),
                      "reference_p90": _r(ref[c].quantile(0.9)),
                      "psi": _r(drift.psi(ref[c].to_numpy("float64"),
                                          live[c].to_numpy("float64")), 3)}
    # the same comparison year by year, for AQI
    if "aqi" in f:
        yr = ref.assign(year=ref["ts"].dt.year).groupby("year")["aqi"].mean()
        out["aqi_mean_same_season_by_year"] = {str(int(k)): _r(v) for k, v in yr.items()}
    return out


def psi_baseline(feats: pd.DataFrame, start="2025-01-01", end="2026-10-31") -> dict:
    """The data-drift check run on every week of the history, where nothing was wrong.
    Shows how high PSI is in normal weeks, i.e. how often the threshold would fire anyway."""
    if feats is None or feats.empty:
        return {}
    f = feats.copy()
    f["ts"] = pd.to_datetime(f["ts"], utc=True)
    weeks = pd.date_range(start, end, freq="7D", tz="UTC")
    scores = {c: [] for c in drift.DATA_FEATURES if c in f}
    for w in weeks:
        live = f[(f["ts"] >= w) & (f["ts"] < w + pd.Timedelta(days=drift.LIVE_DAYS))]
        ref = drift.seasonal_reference(f, w)
        if len(live) < drift.MIN_LIVE_HOURS or len(ref) < 500:
            continue
        for c in scores:
            scores[c].append(drift.psi(ref[c].to_numpy("float64"), live[c].to_numpy("float64")))
    out = {"weeks": len(next(iter(scores.values()), [])), "from": start, "to": end,
           "threshold": drift.PSI_THRESHOLD}
    for c, v in scores.items():
        v = np.array([x for x in v if not np.isnan(x)])
        if len(v):
            out[c] = {"median": _r(np.median(v), 3), "p90": _r(np.quantile(v, 0.9), 3),
                      "p95": _r(np.quantile(v, 0.95), 3), "p99": _r(np.quantile(v, 0.99), 3),
                      "weeks_over_threshold_pct": _r(100 * (v >= drift.PSI_THRESHOLD).mean(), 1)}
    return out


def agent_stats(ledger, feats, alerts_table, reports, calls, failures, drift_table) -> dict:
    led = forecast.forecasts_only(ledger) if ledger is not None and len(ledger) else ledger
    runs = pd.to_datetime(led["issued_ts"], utc=True) if led is not None and len(led) else None
    return {
        "forecast_agent": {
            "runs": int(runs.nunique()) if runs is not None else 0,
            "first_run": str(runs.min()) if runs is not None else None,
            "last_run": str(runs.max()) if runs is not None else None,
            "forecasts": int(len(led)) if led is not None else 0,
            "stale_runs": int(led.drop_duplicates("issued_ts")["stale"].fillna(0).astype(int)
                              .sum()) if led is not None and "stale" in led else 0,
            "live_accuracy": live_accuracy(ledger, feats) if runs is not None else {},
        },
        "alert_quality": alert_quality(ledger, feats) if runs is not None else {},
        "alerts_issued": alerts_issued(alerts_table),
        "weather_reports": reports_written(reports),
        "llm_calls": llm_calls(calls, failures),
        "drift": drift_summary(drift_table),
        "psi_in_normal_weeks": psi_baseline(feats) if feats is not None and len(feats) else {},
        "drift_shift_now": drift_shift(feats, pd.Timestamp.now(tz="UTC").floor("h"))
        if feats is not None and len(feats) else {},
    }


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

    from .agents import CALL_LOG_FG, FAILURE_LOG_FG
    from .feature_pipeline import FEATURES_FG_NAME, FEATURES_FG_VERSION
    from .report import REPORTS_FG_NAME, REPORTS_FG_VERSION

    def table(name, version):
        try:
            return read_with_retry(fs.get_feature_group(name, version=version))
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not read %s: %s", name, type(exc).__name__)
            return pd.DataFrame()

    feats = table(FEATURES_FG_NAME, FEATURES_FG_VERSION)
    stats["agents"] = agent_stats(
        table(forecast.LEDGER_FG_NAME, forecast.LEDGER_FG_VERSION), feats,
        table(alerts.ALERTS_FG_NAME, alerts.ALERTS_FG_VERSION),
        table(REPORTS_FG_NAME, REPORTS_FG_VERSION),
        table(*CALL_LOG_FG), table(*FAILURE_LOG_FG),
        table(drift.DRIFT_FG_NAME, drift.DRIFT_FG_VERSION))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
