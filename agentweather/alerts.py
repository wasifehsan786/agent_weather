"""Alert Agent: fixed hazard rules on the next 24 h of forecasts, alerts for three audiences.

1. Rules (fixed, published thresholds) decide WHETHER there is a hazard and HOW SEVERE.
2. The LLM only writes the wording for each audience. It gets the rule results and must not
   change any number or level; answers that drop the level or are not valid JSON are rejected.
3. If the LLM fails, times out or is rejected, a built-in template writes the text.
4. If the hazards are the same as in the previous run, the previous texts are reused.

Levels, low to high: advisory (1), warning (2), danger (3), emergency (4).
"""
import json
import logging

import pandas as pd

from .llm import CallLog, field_name_in, generate_json

log = logging.getLogger("agentweather.alerts")

ALERTS_FG_NAME = "alerts"
ALERTS_FG_VERSION = 2   # v2 adds the "reused" column (v1 held only the first test runs)
AUDIENCES = ["general_public", "sensitive_groups", "outdoor_workers"]
LEVELS = {"advisory": 1, "warning": 2, "danger": 3, "emergency": 4}

# (metric, kind, direction, threshold, level, hazard name, source of the threshold)
# "max" rules fire when the 24 h maximum reaches the threshold, "min" when the minimum does.
RULES = [
    ("aqi", "max", 101, "advisory", "Unhealthy for sensitive groups", "US EPA AQI 101-150"),
    ("aqi", "max", 151, "warning", "Unhealthy air", "US EPA AQI 151-200"),
    ("aqi", "max", 201, "danger", "Very unhealthy air", "US EPA AQI 201-300"),
    ("aqi", "max", 301, "emergency", "Hazardous air", "US EPA AQI 301+"),
    ("temp_c", "max", 35, "advisory", "Heat", "heat-stress guidance"),
    ("temp_c", "max", 40, "warning", "Extreme heat", "heat-stress guidance"),
    ("temp_c", "max", 45, "danger", "Dangerous heat", "heat-stress guidance"),
    ("temp_c", "min", 4, "advisory", "Cold", "cold-stress guidance"),
    ("temp_c", "min", 0, "warning", "Frost / freezing", "freezing point"),
    ("temp_c", "min", -5, "danger", "Severe cold", "cold-stress guidance"),
    ("uv_index", "max", 6, "advisory", "High UV", "WHO UV index 6-7"),
    ("uv_index", "max", 8, "warning", "Very high UV", "WHO UV index 8-10"),
    ("uv_index", "max", 11, "danger", "Extreme UV", "WHO UV index 11+"),
    ("precip_mm", "max", 2.5, "advisory", "Moderate rain", "rain rate 2.5-7.6 mm/h"),
    ("precip_mm", "max", 7.6, "warning", "Heavy rain", "rain rate 7.6+ mm/h"),
    ("precip_mm", "max", 20, "danger", "Very heavy rain / flash-flood risk",
     "rain rate 20+ mm/h"),
    ("rain", "max", 0.7, "advisory", "Rain likely", "rain probability 70%+"),
    ("wind_speed_ms", "max", 10.8, "advisory", "Strong wind", "Beaufort 6 (10.8+ m/s)"),
    ("wind_speed_ms", "max", 13.9, "warning", "Near-gale wind", "Beaufort 7 (13.9+ m/s)"),
    ("wind_speed_ms", "max", 17.2, "danger", "Gale", "Beaufort 8 (17.2+ m/s)"),
    ("humidity_pct", "min", 20, "advisory", "Very dry air", "relative humidity below 20%"),
]
# Humidity is also dangerous with heat: muggy heat stress (checked with temperature).
MUGGY = {"humidity": 70, "temp": 30, "level": "warning", "hazard": "Muggy heat stress",
         "source": "humidity 70%+ with 30 C+"}

UNITS = {"aqi": "AQI", "temp_c": "°C", "uv_index": "UV index", "precip_mm": "mm/h",
         "rain": "chance", "wind_speed_ms": "m/s", "humidity_pct": "%"}

TEMPLATES = {
    "aqi": {
        "general_public": "Air quality is {hazard_l} (AQI up to {value}) around {when}. "
                          "Limit long or hard outdoor activity.",
        "sensitive_groups": "Children, older adults and people with asthma, heart or lung "
                            "disease should stay indoors where possible and keep "
                            "medicines close. AQI up to {value} around {when}.",
        "outdoor_workers": "Take more breaks, reduce heavy work and wear an N95 mask "
                           "outdoors. AQI up to {value} around {when}.",
    },
    "temp_c": {
        "general_public": "{hazard} expected: temperature {dir} {value}°C around {when}. "
                          "Dress for it and check on neighbours.",
        "sensitive_groups": "Older adults, young children and people with heart conditions "
                            "are most at risk: temperature {dir} {value}°C around {when}. "
                            "Stay in a heated or cooled room.",
        "outdoor_workers": "Temperature {dir} {value}°C around {when}. Plan breaks in "
                           "shelter, drink water and wear suitable layers.",
    },
    "uv_index": {
        "general_public": "{hazard} (index {value}) around {when}. Use shade, a hat and "
                          "sunscreen around midday.",
        "sensitive_groups": "Children and people with light skin burn fastest: UV index "
                            "{value} around {when}. Keep them in the shade at midday.",
        "outdoor_workers": "UV index {value} around {when}: cover skin, wear a hat and "
                           "sunglasses, reapply sunscreen every 2 hours.",
    },
    "precip_mm": {
        "general_public": "{hazard} expected ({value} mm in an hour) around {when}. Avoid "
                          "flooded roads and underpasses.",
        "sensitive_groups": "Plan trips early: {hazard_l} ({value} mm/h) around {when} may "
                            "cause flooding and delays.",
        "outdoor_workers": "{hazard} ({value} mm/h) around {when}: secure sites, avoid "
                           "trenches and electrical work in the rain.",
    },
    "rain": {
        "general_public": "Rain is likely (about {value} chance) around {when}. Carry an "
                          "umbrella.",
        "sensitive_groups": "Rain likely around {when} ({value} chance): plan travel and "
                            "keep warm and dry.",
        "outdoor_workers": "Rain likely around {when} ({value} chance): plan covered work "
                           "and watch for slippery surfaces.",
    },
    "wind_speed_ms": {
        "general_public": "{hazard} up to {value} m/s around {when}. Secure loose items "
                          "and take care on the road.",
        "sensitive_groups": "{hazard} around {when} ({value} m/s) can carry dust: people "
                            "with asthma should limit time outdoors.",
        "outdoor_workers": "{hazard} up to {value} m/s around {when}: stop crane and "
                           "height work, secure materials.",
    },
    "humidity_pct": {
        "general_public": "{hazard} ({value}% humidity) around {when}. Drink water and "
                          "watch for dry skin and eyes.",
        "sensitive_groups": "{hazard} around {when} ({value}%) can irritate airways: keep "
                            "inhalers close.",
        "outdoor_workers": "{hazard} around {when} ({value}%): drink water often.",
    },
}


def next_24h(ledger: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Newest forecast per (metric, target hour) for targets in the next 24 hours."""
    if ledger is None or ledger.empty or "target_ts" not in ledger:
        return pd.DataFrame(columns=["metric", "value", "target_ts", "issued_ts", "base_ts"])
    df = ledger.copy()
    for c in ("target_ts", "issued_ts", "base_ts"):
        df[c] = pd.to_datetime(df[c], utc=True)
    df = df[(df["target_ts"] > now) & (df["target_ts"] <= now + pd.Timedelta(hours=24))]
    df = df.sort_values("issued_ts").drop_duplicates(["metric", "target_ts"], keep="last")
    return df.sort_values(["metric", "target_ts"])


def evaluate(window: pd.DataFrame) -> list[dict]:
    """Apply the fixed rules: at most one hazard (the most severe) per metric."""
    found = {}
    for metric, kind, threshold, level, hazard, source in RULES:
        s = window[window["metric"] == metric]
        if s.empty:
            continue
        row = s.loc[s["value"].idxmax() if kind == "max" else s["value"].idxmin()]
        hit = row["value"] >= threshold if kind == "max" else row["value"] <= threshold
        key = (metric, kind)
        if hit and (key not in found or LEVELS[level] > LEVELS[found[key]["level"]]):
            found[key] = {"metric": metric, "kind": kind, "level": level, "hazard": hazard,
                          "threshold": float(threshold), "value": float(row["value"]),
                          "peak_ts": row["target_ts"], "source": source}
    # muggy heat: an hour that is both humid and hot
    t = window[window["metric"] == "temp_c"].set_index("target_ts")["value"]
    h = window[window["metric"] == "humidity_pct"].set_index("target_ts")["value"]
    both = pd.concat([t.rename("t"), h.rename("h")], axis=1).dropna()
    muggy = both[(both["t"] >= MUGGY["temp"]) & (both["h"] >= MUGGY["humidity"])]
    if len(muggy):
        peak = muggy["h"].idxmax()
        found[("humidity_pct", "muggy")] = {
            "metric": "humidity_pct", "kind": "muggy", "level": MUGGY["level"],
            "hazard": MUGGY["hazard"], "threshold": float(MUGGY["humidity"]),
            "value": float(muggy.loc[peak, "h"]), "peak_ts": peak, "source": MUGGY["source"]}
    hazards = list(found.values())
    hazards.sort(key=lambda x: -LEVELS[x["level"]])
    return hazards


def _fmt(h: dict) -> dict:
    when = pd.Timestamp(h["peak_ts"]).tz_convert("Asia/Karachi").strftime("%a %H:%M")
    v = h["value"]
    value = f"{100 * v:.0f}%" if h["metric"] == "rain" else (f"{v:.0f}" if abs(v) >= 10
                                                              else f"{v:.1f}")
    return {"hazard": h["hazard"], "hazard_l": h["hazard"].lower(), "value": value,
            "when": when, "dir": "up to" if h["kind"] == "max" else "down to"}


def template_text(h: dict) -> dict:
    f = _fmt(h)
    return {a: TEMPLATES[h["metric"]][a].format(**f) for a in AUDIENCES}


def _prompt(hazards: list[dict], city: str) -> str:
    facts = [{"id": i, "hazard": h["hazard"], "level": h["level"], "metric": h["metric"],
              "worst_value": _fmt(h)["value"], "unit": UNITS[h["metric"]],
              "time_local": _fmt(h)["when"], "rule": h["source"]}
             for i, h in enumerate(hazards)]
    return (
        f"You write public weather and air-quality alerts for {city.title()}, Pakistan.\n"
        "Below are hazards found by fixed rules for the next 24 hours. For EACH hazard write "
        "one short message (max 45 words) for each audience: general_public, "
        "sensitive_groups (children, older adults, people with asthma, heart or lung "
        "disease), outdoor_workers. Plain, calm, practical English with one clear action.\n"
        "Rules: use the worst_value, unit and time_local exactly as given; do not invent "
        "numbers; do not change or soften the level; each message must contain the "
        "worst_value. Write in plain words; never copy names like worst_value or time_local.\n"
        'Answer only JSON: {"alerts": [{"id": 0, "general_public": "...", '
        '"sensitive_groups": "...", "outdoor_workers": "..."}, ...]}\n\n'
        f"Hazards: {json.dumps(facts, ensure_ascii=False)}"
    )


def _validator(hazards: list[dict]):
    def check(obj):
        items = obj.get("alerts") if isinstance(obj, dict) else None
        if not isinstance(items, list) or len(items) != len(hazards):
            return "wrong number of alerts"
        for item in items:
            i = item.get("id")
            if not isinstance(i, int) or not 0 <= i < len(hazards):
                return "bad id"
            value = _fmt(hazards[i])["value"].rstrip("%")
            for a in AUDIENCES:
                text = item.get(a)
                if not isinstance(text, str) or not 5 <= len(text.split()) <= 70:
                    return f"alert {i} {a}: missing or wrong length"
                if value not in text:
                    return f"alert {i} {a}: does not contain the value {value}"
                name = field_name_in(text)
                if name:
                    return f"alert {i} {a}: contains the field name '{name}'"
        return None
    return check


def signature(hazards: list[dict]) -> str:
    return "|".join(sorted(f"{h['metric']}:{h['kind']}:{h['level']}" for h in hazards))


def write_texts(hazards: list[dict], calls: CallLog, city: str,
                previous: pd.DataFrame | None = None) -> tuple[list[dict], str, bool]:
    """(texts per hazard, who wrote them: 'llm' or 'template', reused from the last run?).

    Text is reused only when the hazards are unchanged AND the LLM wrote it; after a
    template fallback the LLM is tried again on the next run.
    """
    if not hazards:
        return [], "none", False
    if previous is not None and len(previous) and \
            previous["signature"].iloc[0] == signature(hazards) and \
            previous["text_source"].iloc[0] == "llm":
        prev = previous.set_index(["metric", "kind"])
        out = []
        for h in hazards:
            r = prev.loc[(h["metric"], h["kind"])]
            out.append({a: r[a] for a in AUDIENCES})
        return out, "llm", True
    answer = generate_json(_prompt(hazards, city), "alert", calls, _validator(hazards))
    if answer:
        by_id = {item["id"]: item for item in answer["alerts"]}
        return ([{a: by_id[i][a] for a in AUDIENCES} for i in range(len(hazards))],
                "llm", False)
    return [template_text(h) for h in hazards], "template", False


def build_rows(hazards, texts, source, city, issued, previous,
               reused: bool = False) -> pd.DataFrame:
    prev_levels = {} if previous is None or not len(previous) else \
        {(r.metric, r.kind): LEVELS[r.level] for r in previous.itertuples()}
    rows = []
    for h, t in zip(hazards, texts):
        new = LEVELS[h["level"]] > prev_levels.get((h["metric"], h["kind"]), 0)
        rows.append({"city": city, "issued_ts": issued, "metric": h["metric"],
                     "kind": h["kind"], "level": h["level"], "severity": LEVELS[h["level"]],
                     "hazard": h["hazard"], "value": h["value"], "threshold": h["threshold"],
                     "peak_ts": pd.Timestamp(h["peak_ts"]), "rule": h["source"],
                     "is_new": int(new), "text_source": source, "reused": int(reused),
                     "signature": signature(hazards), **t})
    return pd.DataFrame(rows)
