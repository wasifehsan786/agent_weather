import sys
import types

import pytest

from agentweather import hopsworks_login


def _fake_hopsworks(monkeypatch, fail_times):
    calls = {"n": 0}

    def login(**kwargs):
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise RuntimeError("503")
        return "project"

    monkeypatch.setitem(sys.modules, "hopsworks", types.SimpleNamespace(login=login))
    monkeypatch.setenv("HOPSWORKS_API_KEY", "x")
    monkeypatch.setattr(hopsworks_login.time, "sleep", lambda s: None)
    return calls


def test_login_retries_then_succeeds(monkeypatch):
    calls = _fake_hopsworks(monkeypatch, fail_times=2)
    assert hopsworks_login.login(attempts=5) == "project"
    assert calls["n"] == 3


def test_login_gives_up_after_all_attempts(monkeypatch):
    calls = _fake_hopsworks(monkeypatch, fail_times=99)
    with pytest.raises(RuntimeError):
        hopsworks_login.login(attempts=3)
    assert calls["n"] == 3


def test_missing_secret_is_not_retried(monkeypatch):
    calls = _fake_hopsworks(monkeypatch, fail_times=0)
    monkeypatch.delenv("HOPSWORKS_API_KEY")
    with pytest.raises(KeyError):
        hopsworks_login.login(attempts=3)
    assert calls["n"] == 0


class _FakeStats:
    def __init__(self, enabled):
        self.enabled = enabled


class _FakeFG:
    name = "raw_observations"

    def __init__(self, enabled):
        self._cfg = _FakeStats(enabled)
        self.saved = 0

    @property
    def statistics_config(self):
        return self._cfg

    @statistics_config.setter
    def statistics_config(self, value):
        self._cfg = _FakeStats(bool(value))

    def update_statistics_config(self):
        self.saved += 1


def test_no_statistics_turns_off_and_saves_once():
    fg = _FakeFG(enabled=True)
    assert hopsworks_login.no_statistics(fg) is fg
    assert fg.statistics_config.enabled is False and fg.saved == 1
    hopsworks_login.no_statistics(fg)          # already off: nothing to save
    assert fg.saved == 1


def test_no_statistics_never_raises():
    class Broken:
        name = "x"

        @property
        def statistics_config(self):
            raise RuntimeError("api down")

    hopsworks_login.no_statistics(Broken())


def test_read_with_retry_recovers(monkeypatch):
    monkeypatch.setattr(hopsworks_login.time, "sleep", lambda s: None)

    class FG:
        name, n = "weather_features", 0

        def read(self):
            self.n += 1
            if self.n < 3:
                raise RuntimeError("release unlocked lock")
            return "rows"

    fg = FG()
    assert hopsworks_login.read_with_retry(fg) == "rows" and fg.n == 3
