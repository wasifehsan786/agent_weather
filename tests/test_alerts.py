import pandas as pd
import pytest

from agentweather import agents, alerts, llm

NOW = pd.Timestamp("2026-12-16 00:00", tz="UTC")


def _ledger(values: dict) -> pd.DataFrame:
    """values: {metric: list of 24 hourly forecasts for the next 24 hours}."""
    rows = []
    for metric, vals in values.items():
        for i, v in enumerate(vals):
            target = NOW + pd.Timedelta(hours=i + 1)
            rows.append({"metric": metric, "value": float(v), "target_ts": target,
                         "base_ts": target - pd.Timedelta(hours=24),
                         "issued_ts": target - pd.Timedelta(hours=24)})
    return pd.DataFrame(rows)


def test_window_keeps_only_the_next_24_hours():
    led = _ledger({"aqi": [100] * 24})
    old = led.iloc[[0]].assign(target_ts=NOW - pd.Timedelta(hours=1))
    w = alerts.next_24h(pd.concat([led, old]), NOW)
    assert len(w) == 24 and (w["target_ts"] > NOW).all()


def test_most_severe_level_per_metric_and_peak_time():
    vals = [90] * 24
    vals[10] = 175           # unhealthy at hour 11
    w = alerts.next_24h(_ledger({"aqi": vals}), NOW)
    h = alerts.evaluate(w)
    assert len(h) == 1
    assert h[0]["level"] == "warning" and h[0]["value"] == 175
    assert h[0]["peak_ts"] == NOW + pd.Timedelta(hours=11)


def test_cold_uses_the_minimum_and_heat_the_maximum():
    temps = [8] * 24
    temps[5] = -1            # frost
    h = alerts.evaluate(alerts.next_24h(_ledger({"temp_c": temps}), NOW))
    assert [(x["kind"], x["level"]) for x in h] == [("min", "warning")]


def test_no_hazard_on_a_calm_day():
    calm = {"aqi": [40] * 24, "temp_c": [20] * 24, "uv_index": [3] * 24,
            "precip_mm": [0] * 24, "rain": [0.1] * 24, "wind_speed_ms": [3] * 24,
            "humidity_pct": [50] * 24}
    assert alerts.evaluate(alerts.next_24h(_ledger(calm), NOW)) == []


def test_muggy_heat_needs_heat_and_humidity_in_the_same_hour():
    t, h = [25] * 24, [80] * 24
    t[3] = 33
    found = alerts.evaluate(alerts.next_24h(_ledger({"temp_c": t, "humidity_pct": h}), NOW))
    assert any(x["kind"] == "muggy" for x in found)


def test_template_has_every_audience_and_the_value():
    vals = [120] * 24
    h = alerts.evaluate(alerts.next_24h(_ledger({"aqi": vals}), NOW))
    t = alerts.template_text(h[0])
    assert set(t) == set(alerts.AUDIENCES) and all("120" in s for s in t.values())


def test_falls_back_to_template_without_a_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    h = alerts.evaluate(alerts.next_24h(_ledger({"aqi": [160] * 24}), NOW))
    calls = llm.CallLog()
    texts, source, reused = alerts.write_texts(h, calls, "islamabad")
    assert source == "template" and not reused and "160" in texts[0]["general_public"]
    assert calls.failures()["status"].tolist() == ["no_key"]


def test_llm_answer_is_used_when_valid_and_rejected_when_it_drops_the_value(monkeypatch):
    h = alerts.evaluate(alerts.next_24h(_ledger({"aqi": [160] * 24}), NOW))
    good = {"alerts": [{"id": 0, "general_public": "Air is unhealthy, AQI 160 tonight. "
                        "Stay inside.",
                        "sensitive_groups": "With AQI 160, keep children and elderly "
                        "indoors today.",
                        "outdoor_workers": "AQI 160: wear an N95 mask and rest often."}]}
    bad = {"alerts": [{"id": 0, "general_public": "The air is bad, please stay inside.",
                       "sensitive_groups": "Keep children indoors today please.",
                       "outdoor_workers": "Wear a mask and rest often outside."}]}
    check = alerts._validator(h)
    assert check(good) is None
    assert "does not contain the value" in check(bad)


def test_same_hazards_reuse_the_previous_llm_text_but_retry_after_a_template(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    h = alerts.evaluate(alerts.next_24h(_ledger({"aqi": [160] * 24}), NOW))
    first = alerts.build_rows(h, [alerts.template_text(h[0])], "llm", "islamabad",
                              NOW, None)
    assert first["is_new"].tolist() == [1]
    texts, source, reused = alerts.write_texts(h, llm.CallLog(), "islamabad", first)
    assert source == "llm" and reused
    again = alerts.build_rows(h, texts, source, "islamabad", NOW, first, reused)
    assert again["is_new"].tolist() == [0] and again["reused"].tolist() == [1]
    # a reused row still counts as LLM text, so it can be reused again
    _, s3, r3 = alerts.write_texts(h, llm.CallLog(), "islamabad", again)
    assert s3 == "llm" and r3
    # after a template, the LLM is tried again
    from_template = first.assign(text_source="template")
    calls = llm.CallLog()
    _, source2, reused2 = alerts.write_texts(h, calls, "islamabad", from_template)
    assert source2 == "template" and not reused2 and len(calls.rows) == 1


def test_previous_run_must_be_recent():
    from agentweather import state

    h = alerts.evaluate(alerts.next_24h(_ledger({"aqi": [160] * 24}), NOW))
    rows = alerts.build_rows(h, [alerts.template_text(h[0])], "llm", "islamabad", NOW, None)
    old = {"alerts": state.alerts_state(rows, NOW - pd.Timedelta(hours=2))}
    assert state.previous_alerts(old, NOW) is None
    recent = {"alerts": state.alerts_state(rows, NOW - pd.Timedelta(minutes=60))}
    prev = state.previous_alerts(recent, NOW)
    assert len(prev) == 1 and prev["text_source"].iloc[0] == "llm"
    # what the Alert Agent needs from the previous run survives the round trip
    texts, source, reused = alerts.write_texts(h, llm.CallLog(), "islamabad", prev)
    assert reused and texts[0]["general_public"] == rows["general_public"].iloc[0]


def test_llm_call_is_logged_with_status_and_latency(monkeypatch):
    class Resp:
        ok, status_code, text = False, 429, "quota exceeded"

    posts = []
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: posts.append(1) or Resp())
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    calls = llm.CallLog()
    assert llm.generate_json("hi", "alert", calls, lambda o: None) is None
    df = calls.frame()
    assert len(df) == len(llm.MODELS) and set(df["status"]) == {"http_error"}
    assert len(posts) == 2 * len(llm.MODELS)        # each busy model was tried twice
    assert "HTTP 429" in df["error"].iloc[0] and "k" not in df["prompt"].iloc[0]
    assert len(agents.log_frame(calls)["call_id"].unique()) == len(df)


def test_key_is_trimmed_and_never_appears_in_the_log(monkeypatch):
    seen = {}

    def boom(url, json, timeout, headers):
        seen["key"] = headers["x-goog-api-key"]
        raise llm.requests.exceptions.InvalidHeader(
            f"Invalid header value: {headers['x-goog-api-key']!r}")

    monkeypatch.setenv("GEMINI_API_KEY", "AQ.SECRETKEY123\n")
    monkeypatch.setattr(llm.requests, "post", boom)
    calls = llm.CallLog()
    llm.generate_json("hi", "alert", calls, lambda o: None)
    assert seen["key"] == "AQ.SECRETKEY123"
    text = calls.frame().to_string()
    assert "SECRET" not in text and "AQ.SEC" not in text and "<key hidden>" in text


def test_a_good_answer_is_returned(monkeypatch):
    class Resp:
        ok, status_code = True, 200
        text = ""

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": '{"x": 1}'}]}}]}

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: Resp())
    calls = llm.CallLog()
    assert llm.generate_json("hi", "alert", calls, lambda o: None) == {"x": 1}
    assert calls.frame()["status"].tolist() == ["ok"]


def test_unreadable_ledger_gives_an_empty_window_not_a_crash():
    assert alerts.next_24h(pd.DataFrame(), NOW).empty
    assert alerts.evaluate(alerts.next_24h(pd.DataFrame(), NOW)) == []


def test_field_names_are_not_allowed_in_public_text():
    from agentweather.llm import field_name_in
    assert field_name_in("AQI up to 160 at worst_value around Fri 18:00") == "worst_value"
    assert field_name_in("Air quality is unhealthy (AQI 160). Wear an N95 mask; 2.5 mm/h.") \
        is None
