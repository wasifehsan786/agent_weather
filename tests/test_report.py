import pandas as pd

from agentweather import alerts, llm, report
from tests.test_alerts import NOW, _ledger


def _window():
    led = _ledger({"temp_c": [5 + (i % 12) for i in range(24)],
                   "aqi": [120 + i for i in range(24)],
                   "rain": [0.1] * 23 + [0.8], "precip_mm": [0.0] * 23 + [1.2],
                   "wind_speed_ms": [2.0] * 24, "wind_deg": [350.0] * 12 + [10.0] * 12,
                   "uv_index": [0] * 8 + [3] * 8 + [0] * 8, "humidity_pct": [60] * 24})
    return alerts.next_24h(led, NOW)


def _alert_rows(window):
    h = alerts.evaluate(window)
    return alerts.build_rows(h, [alerts.template_text(x) for x in h], "template",
                             "islamabad", NOW, None)


def test_due_daily_once_after_six_local_and_after_new_alerts():
    before = pd.Timestamp("2026-12-19 00:30", tz="UTC")     # 05:30 local
    after = pd.Timestamp("2026-12-19 01:10", tz="UTC")      # 06:10 local
    assert report.due(before, None, False) is None
    assert report.due(after, None, False) == "daily"
    done = pd.DataFrame({"issued_ts": [after]})
    assert report.due(after + pd.Timedelta(hours=3), done, False) is None
    assert report.due(after + pd.Timedelta(hours=3), done, True) == "new_alert"
    yesterday = pd.DataFrame({"issued_ts": [after - pd.Timedelta(days=1)]})
    assert report.due(after, yesterday, False) == "daily"


def test_facts_are_computed_not_guessed():
    w = _window()
    f = report.facts(w, _alert_rows(w), "islamabad")
    assert f["temperature"]["high_c"] == 16 and f["temperature"]["low_c"] == 5
    assert f["air_quality"]["aqi_max"] == 143
    assert f["air_quality"]["category_at_worst"] == "unhealthy for sensitive groups"
    assert f["rain"]["max_chance_pct"] == 80 and f["rain"]["total_mm"] == 1.2
    assert f["wind"]["mostly_from"] == "north"           # 350 and 10 degrees average to 0
    assert [a["hazard"] for a in f["alerts"]] == ["Unhealthy for sensitive groups",
                                                  "Rain likely"]


def test_template_keeps_the_key_numbers_and_alerts(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    w = _window()
    f = report.facts(w, _alert_rows(w), "islamabad")
    text, source = report.write(f, "daily", llm.CallLog())
    assert source == "template"
    for n in report.must_contain(f):
        assert n in text["headline"] + text["body"]
    assert "Rain likely" in text["body"]


def test_validator_rejects_a_report_without_the_numbers():
    w = _window()
    f = report.facts(w, _alert_rows(w), "islamabad")
    check = report._validator(f)
    words = " ".join(["calm"] * 90)
    assert "does not contain" in check({"headline": "A quiet day ahead for the city",
                                        "body": words})
    good = (f"Unhealthy air for sensitive groups, AQI 143, and rain likely later. "
            f"Temperatures from 5 to 16 degrees. " + words)
    assert check({"headline": "Unhealthy air and rain likely in Islamabad", "body": good}) \
        is None
    # 1 Jan: the LLM wrote "an aqi_min of 133 and an aqi_max of 167" in a public report
    leaked = good.replace("AQI 143", "AQI 143 (aqi_max)")
    assert "field name 'aqi_max'" in check({"headline": "Unhealthy air and rain likely in "
                                                        "Islamabad", "body": leaked})
