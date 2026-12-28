import json

import pandas as pd
import pytest

pytest.importorskip("langgraph")

from agentweather import agents, forecast, graph, state  # noqa: E402

NOW = pd.Timestamp("2026-12-22 03:00", tz="UTC")     # 08:00 Islamabad


@pytest.fixture
def fake(monkeypatch):
    """Replace Hopsworks with an in-memory ledger and record which agents ran."""
    ran, ledger = [], []
    monkeypatch.setattr(agents, "read_since",
                        lambda fs, nv, col, since: pd.concat(ledger, ignore_index=True)
                        if ledger and nv[0] == forecast.LEDGER_FG_NAME else pd.DataFrame())
    monkeypatch.setattr(forecast, "migrate_ledger", lambda fs: 0)
    monkeypatch.setattr(forecast, "write_ledger", lambda fs, rows: ledger.append(rows))
    monkeypatch.setattr(forecast, "run", lambda project, now, save=True:
                        ran.append("forecast") or pd.DataFrame(
                            {c: [0] for c in forecast.LEDGER_COLUMNS}).assign(
                                metric="temp_c", state_json=""))

    def alerts_(fs, now, calls, ledger_rows, current, shared):
        ran.append("alert")
        return pd.DataFrame({"is_new": [1], "signature": ["aqi:max:warning"],
                             "text_source": ["llm"], "metric": ["aqi"], "kind": ["max"],
                             "level": ["warning"], "general_public": ["a"],
                             "sensitive_groups": ["b"], "outdoor_workers": ["c"]}), \
            pd.DataFrame({"x": [1]})

    monkeypatch.setattr(agents, "run_alerts", alerts_)
    monkeypatch.setattr(agents, "run_report",
                        lambda *a: ran.append("report") or pd.DataFrame({"x": [1]}))
    monkeypatch.setattr(agents, "run_drift",
                        lambda *a: ran.append("drift") or (None, {"retrain": True}))
    monkeypatch.setattr(agents, "write_call_logs", lambda fs, calls: None)
    return ran, ledger


def _run(now):
    return graph.build_graph({"project": None, "fs": None, "calls": None}).invoke(
        {"now": now, "errors": []})


def test_first_run_does_every_agent_and_saves_state(fake):
    ran, ledger = fake
    out = _run(NOW)
    assert ran == ["forecast", "alert", "report", "drift"] and out["errors"] == []
    saved = state.load(pd.concat(ledger))
    assert saved["last_report"] and saved["last_drift_check"] and saved["last_retrain"]
    assert saved["alerts"]["signature"] == "aqi:max:warning"


def test_next_run_reads_the_state_and_skips_what_is_not_due(fake, monkeypatch):
    ran, ledger = fake
    _run(NOW)
    ran.clear()
    # same alerts, no longer new: no report; drift already checked today
    monkeypatch.setattr(agents, "report_reason", lambda now, rows, shared: None)
    _run(NOW + pd.Timedelta(hours=1))
    assert ran == ["forecast", "alert"]


def test_a_failing_agent_does_not_stop_the_others(fake, monkeypatch):
    ran, ledger = fake

    def broken(*a):
        raise RuntimeError("boom")

    monkeypatch.setattr(agents, "run_alerts", broken)
    out = _run(NOW)
    assert out["errors"] == ["Alert Agent: RuntimeError"]
    assert "drift" in ran                                  # later agents still ran
    saved = state.load(pd.concat(ledger))                  # and the state was saved
    assert saved["errors"] == ["Alert Agent: RuntimeError"]


def test_state_rows_are_not_forecasts():
    row = state.to_row({"x": 1}, "islamabad", NOW)
    assert forecast.forecasts_only(row).empty
    assert json.loads(row["state_json"].iloc[0]) == {"x": 1}


def test_one_ledger_write_holds_forecasts_and_state(fake):
    ran, ledger = fake
    _run(NOW)
    assert len(ledger) == 1                                  # a single write per run
    written = ledger[0]
    assert set(written["metric"]) == {"temp_c", forecast.STATE_METRIC}
