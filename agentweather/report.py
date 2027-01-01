"""Weather Report Agent: one news-style report from the forecasts and the alerts.

Runs inside the hourly agents run, but writes a report only when one is due:
  * daily     - the first run at or after REPORT_HOUR_LOCAL each day, and
  * new_alert - whenever the Alert Agent raised a new or more severe alert.

The numbers come from the forecasts (summarised here, never by the LLM). The LLM only
writes the wording and must keep the key numbers; otherwise a built-in template is used.
"""
import json
import logging
import math

import pandas as pd

from .llm import CallLog, field_name_in, generate_json

log = logging.getLogger("agentweather.report")

REPORTS_FG_NAME = "weather_reports"
REPORTS_FG_VERSION = 1
LOCAL_TZ = "Asia/Karachi"
REPORT_HOUR_LOCAL = 6

AQI_CATEGORIES = [(50, "good"), (100, "moderate"), (150, "unhealthy for sensitive groups"),
                  (200, "unhealthy"), (300, "very unhealthy"), (10_000, "hazardous")]
COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west",
           "north-west"]


def aqi_category(v: float) -> str:
    return next(name for top, name in AQI_CATEGORIES if v <= top)


def compass(deg: float) -> str:
    return COMPASS[int(((deg % 360) + 22.5) // 45) % 8]


def _local(ts) -> str:
    return pd.Timestamp(ts).tz_convert(LOCAL_TZ).strftime("%a %H:%M")


def due(now: pd.Timestamp, previous: pd.DataFrame, new_alert: bool) -> str | None:
    """'new_alert', 'daily' or None."""
    if new_alert:
        return "new_alert"
    local_now = now.tz_convert(LOCAL_TZ)
    slot = local_now.normalize() + pd.Timedelta(hours=REPORT_HOUR_LOCAL)
    if local_now < slot:
        return None
    if previous is not None and len(previous):
        last = pd.to_datetime(previous["issued_ts"], utc=True).max().tz_convert(LOCAL_TZ)
        if last >= slot:
            return None
    return "daily"


def facts(window: pd.DataFrame, alert_rows: pd.DataFrame, city: str) -> dict:
    """The numbers the report may use, all computed here."""
    def series(metric):
        return window[window["metric"] == metric].set_index("target_ts")["value"]

    out = {"city": city.title(), "period": "next 24 hours", "alerts": []}
    if len(window):
        out["from_local"] = _local(window["target_ts"].min())
        out["to_local"] = _local(window["target_ts"].max())
    t = series("temp_c")
    if len(t):
        out["temperature"] = {"high_c": round(t.max(), 1), "high_at": _local(t.idxmax()),
                              "low_c": round(t.min(), 1), "low_at": _local(t.idxmin())}
    a = series("aqi")
    if len(a):
        out["air_quality"] = {"aqi_max": int(round(a.max())), "max_at": _local(a.idxmax()),
                              "aqi_min": int(round(a.min())),
                              "category_at_worst": aqi_category(a.max())}
    r, p = series("rain"), series("precip_mm")
    if len(r):
        out["rain"] = {"max_chance_pct": int(round(100 * r.max())),
                       "most_likely_at": _local(r.idxmax()),
                       "total_mm": round(float(p.clip(lower=0).sum()), 1) if len(p) else 0.0}
    w, d = series("wind_speed_ms"), series("wind_deg")
    if len(w):
        wind = {"max_ms": round(w.max(), 1), "average_ms": round(w.mean(), 1)}
        if len(d):
            rad = d.map(math.radians)
            mean = math.degrees(math.atan2(rad.map(math.sin).mean(), rad.map(math.cos).mean()))
            wind["mostly_from"] = compass(mean)
        out["wind"] = wind
    u = series("uv_index")
    if len(u):
        out["uv"] = {"max": round(u.max(), 1), "max_at": _local(u.idxmax())}
    h = series("humidity_pct")
    if len(h):
        out["humidity"] = {"min_pct": int(round(h.min())), "max_pct": int(round(h.max()))}
    for row in (alert_rows.itertuples() if alert_rows is not None else []):
        out["alerts"].append({"level": row.level, "hazard": row.hazard,
                              "advice": row.general_public})
    return out


def must_contain(f: dict) -> list[str]:
    """Numbers a report must keep: temperature high/low and the worst AQI."""
    keep = []
    if "temperature" in f:
        keep += [_num(f["temperature"]["high_c"]), _num(f["temperature"]["low_c"])]
    if "air_quality" in f:
        keep.append(str(f["air_quality"]["aqi_max"]))
    return keep


def _num(v: float) -> str:
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}"


def template(f: dict, reason: str) -> dict:
    t, a, r, w = (f.get(k, {}) for k in ("temperature", "air_quality", "rain", "wind"))
    if f["alerts"]:
        top = f["alerts"][0]
        headline = f"{f['city']}: {top['hazard']} {top['level']} for the next 24 hours"
    else:
        headline = f"{f['city']} weather for the next 24 hours"
    parts = []
    if t:
        parts.append(f"Temperatures in {f['city']} will range from {_num(t['low_c'])}°C "
                     f"(around {t['low_at']}) to {_num(t['high_c'])}°C (around "
                     f"{t['high_at']}).")
    if r:
        parts.append(f"The chance of rain peaks at {r['max_chance_pct']}% around "
                     f"{r['most_likely_at']}, with about {_num(r['total_mm'])} mm in total.")
    if w:
        parts.append(f"Winds average {_num(w['average_ms'])} m/s, up to {_num(w['max_ms'])} "
                     f"m/s" + (f", mostly from the {w['mostly_from']}." if 'mostly_from' in w
                               else "."))
    if a:
        parts.append(f"Air quality reaches AQI {a['aqi_max']} around {a['max_at']}, which "
                     f"is {a['category_at_worst']}.")
    if "uv" in f:
        parts.append(f"UV peaks at {_num(f['uv']['max'])} around {f['uv']['max_at']}.")
    for al in f["alerts"]:
        parts.append(f"{al['level'].capitalize()}: {al['hazard']}. {al['advice']}")
    return {"headline": headline, "body": " ".join(parts)}


def _prompt(f: dict, reason: str) -> str:
    why = ("a new weather or air-quality alert was just issued" if reason == "new_alert"
           else "this is the daily morning report")
    return (
        f"Write a short news-style weather report for {f['city']}, Pakistan ({why}).\n"
        "Use ONLY the facts below; do not invent numbers, places or causes. Keep the numbers "
        "exactly as written. Write every quantity in plain words (\"the highest AQI\", not "
        "\"aqi_max\"); never copy the names of the facts. "
        "Open with the most important point (alerts first, if any). "
        "Mention every alert and its advice. Plain, calm English, like a local news bulletin.\n"
        "Headline: 4-15 words. Body: 80-220 words in 2-4 short paragraphs.\n"
        'Answer only JSON: {"headline": "...", "body": "..."}\n\n'
        f"Facts: {json.dumps(f, ensure_ascii=False)}"
    )


def _validator(f: dict):
    keep = must_contain(f)

    def check(obj):
        if not isinstance(obj, dict):
            return "not a JSON object"
        head, body = obj.get("headline"), obj.get("body")
        if not isinstance(head, str) or not 4 <= len(head.split()) <= 15:
            return "headline missing or wrong length"
        if not isinstance(body, str) or not 60 <= len(body.split()) <= 300:
            return "body missing or wrong length"
        text = f"{head} {body}"
        name = field_name_in(text)
        if name:
            return f"contains the field name '{name}'"
        for n in keep:
            if n not in text:
                return f"does not contain {n}"
        for al in f["alerts"]:
            if al["hazard"].split()[0].lower() not in text.lower():
                return f"does not mention the alert '{al['hazard']}'"
        return None
    return check


def write(f: dict, reason: str, calls: CallLog) -> tuple[dict, str]:
    answer = generate_json(_prompt(f, reason), "report", calls, _validator(f))
    if answer:
        return {"headline": answer["headline"].strip(), "body": answer["body"].strip()}, "llm"
    return template(f, reason), "template"


def build_row(report: dict, source: str, reason: str, f: dict, city: str,
              now: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame([{
        "city": city, "issued_ts": now, "reason": reason, "headline": report["headline"],
        "body": report["body"], "text_source": source, "alert_count": len(f["alerts"]),
        "facts_json": json.dumps(f, ensure_ascii=False)}])
