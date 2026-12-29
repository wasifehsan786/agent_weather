import os
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("altair")

DASH = Path(__file__).resolve().parent.parent / "dashboard"
sys.path.insert(0, str(DASH))

import data as D  # noqa: E402
from demo import demo_data  # noqa: E402

NOW = pd.Timestamp("2026-12-28 10:00", tz="UTC")


def test_outlook_covers_the_next_24_hours_and_rain_is_in_percent():
    d = demo_data(NOW)
    out = D.outlook(d["ledger"], NOW)
    assert set(out["metric"]) >= {"aqi", "temp_c", "rain", "wind_deg"}
    assert (out["target_ts"] > NOW).all()
    assert out[out["metric"] == "rain"]["value"].max() == pytest.approx(10.0)


def test_cards_alerts_and_timeline():
    d = demo_data(NOW)
    cards = D.summary_cards(D.outlook(d["ledger"], NOW))
    assert {c["metric"] for c in cards} >= {"aqi", "temp_c", "humidity_pct", "uv_index"}
    wind = next(c for c in cards if c["metric"] == "wind_deg")
    assert wind["value"] == "NW · 320°" and "north-west" in wind["detail"]
    assert D.current_alerts(d["ledger"])["level"].tolist() == ["warning"]
    assert (D.alert_timeline(d["ledger"])["level"] == 2).all()


def test_drift_calls_and_shap_shaping():
    d = demo_data(NOW)
    last = D.latest_drift(d["drift"])
    assert last["ts"].nunique() == 1 and len(last) == 4
    assert set(D.drift_events(d["drift"])["metric"]) == {"aqi", "humidity_pct"}
    s = D.call_stats(d["calls"])
    assert s["calls"] == 20 and s["failed"] == 4
    g = D.shap_groups(d["shap"])
    assert g.groupby("metric")["share"].sum().round(6).eq(1).all()


def test_empty_tables_do_not_break_shaping():
    empty = pd.DataFrame()
    assert D.outlook(empty, NOW).empty and D.summary_cards(D.outlook(empty, NOW)) == []
    assert D.current_alerts(empty).empty and D.latest_drift(empty).empty
    assert D.call_stats(empty)["calls"] == 0 and D.shap_groups(empty).empty


def test_the_app_renders_every_tab_on_demo_data(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("AW_DASHBOARD_DEMO", "1")
    monkeypatch.chdir(DASH)
    at = AppTest.from_file(str(DASH / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert at.title[0].value == "AgentWeather · Islamabad"
    assert len(at.tabs) == 5 and len(at.metric) >= 8
    os.environ.pop("AW_DASHBOARD_DEMO", None)


def test_dashboard_imports_without_ml_packages():
    """The deployed dashboard installs no scikit-learn/joblib; importing its data module and
    listing models must not need them (this broke the first deploy on 29 Dec)."""
    import subprocess

    code = ("import sys; sys.modules['joblib'] = None; sys.modules['sklearn'] = None\n"
            f"sys.path.insert(0, {str(DASH)!r})\n"
            "import data\n"
            "class R:\n"
            "    def get_models(self, name): return []\n"
            "class P:\n"
            "    def get_model_registry(self): return R()\n"
            "assert data.models_in_use(P()).empty\n")
    subprocess.run([sys.executable, "-c", code], check=True)
