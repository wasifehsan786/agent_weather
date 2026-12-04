import pytest
import requests

from agentweather import http


class _Resp:
    def __init__(self, status, body="", data=None):
        self.status_code, self.text, self._data = status, body, data
        self.ok = 200 <= status < 300
        self.reason = {200: "OK", 400: "Bad Request", 429: "Too Many Requests",
                       503: "Service Unavailable"}.get(status, "")

    def json(self):
        if self._data is None:
            raise ValueError("no json")
        return self._data


def _patch(monkeypatch, answers):
    calls = []

    def fake_get(url, params, timeout):
        calls.append(params)
        a = answers[min(len(calls), len(answers)) - 1]
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(http.requests, "get", fake_get)
    monkeypatch.setattr(http.time, "sleep", lambda s: None)
    return calls


def test_retries_429_then_succeeds(monkeypatch):
    calls = _patch(monkeypatch, [_Resp(429, "slow down"), _Resp(200, data={"x": 1})])
    assert http.get_json("https://api.example", {"appid": "SECRET"}, attempts=3) == {"x": 1}
    assert len(calls) == 2


def test_bad_request_is_not_retried_and_reason_is_kept(monkeypatch):
    calls = _patch(monkeypatch, [_Resp(400, '{"error":true,"reason":"bad hourly"}')])
    with pytest.raises(RuntimeError) as err:
        http.get_json("https://api.example", {"appid": "SECRET"}, attempts=3)
    assert len(calls) == 1
    assert "HTTP 400" in str(err.value) and "bad hourly" in str(err.value)
    assert "SECRET" not in str(err.value)


def test_network_errors_and_5xx_are_retried(monkeypatch):
    calls = _patch(monkeypatch, [requests.ConnectionError(), _Resp(503), _Resp(503)])
    with pytest.raises(RuntimeError, match="HTTP 503"):
        http.get_json("https://api.example", {}, attempts=3)
    assert len(calls) == 3
