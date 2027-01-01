"""One small LLM client (Gemini, free tier) that logs every call.

Every call is recorded in memory as a row for the agent call log: time, agent, model,
prompt, response, latency, status and error. Calls that do not succeed (network error,
HTTP error, timeout, empty or invalid answer) are also failure-log rows. The caller decides
what "valid" means and always has a fallback, so a failed call never stops an agent.

The API key is sent in a header, never in the URL, so it cannot leak into logs.
"""
import json
import re
import logging
import os
import time

import pandas as pd
import requests

log = logging.getLogger("agentweather.llm")

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# Tried in order; the first model that answers is used. Override with GEMINI_MODEL.
# (gemini-2.5-flash is no longer offered to new keys, Dec 2026.)
# Order from the call log (16 Dec - 1 Jan): gemini-3.5-flash-lite answered 31 of 32 calls;
# gemini-flash-latest only 6 of 40 (mostly no answer within TIMEOUT_S, or HTTP 503 "busy").
MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-latest"]
BUSY_STATUS = {429, 503}   # "high demand" / rate limit: wait once, then try again
BUSY_WAIT_S = 8
TIMEOUT_S = 40
MAX_PROMPT_LOG = 4000      # characters kept in the log, so one row stays small


class CallLog:
    """Collects one row per LLM call; written to Hopsworks by the agents runner."""

    def __init__(self):
        self.rows: list[dict] = []

    def add(self, **row):
        self.rows.append(row)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def failures(self) -> pd.DataFrame:
        df = self.frame()
        return df[df["status"] != "ok"] if len(df) else df


_FIELD_NAME = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")


def field_name_in(text: str) -> str | None:
    """A data field name (like aqi_max or worst_value) copied into public text, if any.
    Readers should see plain words, never the names used inside the system."""
    m = _FIELD_NAME.search(text or "")
    return m.group(0) if m else None


def _models() -> list[str]:
    first = os.environ.get("GEMINI_MODEL")
    return ([first] if first else []) + [m for m in MODELS if m != first]


def _hide_key(message: str, key: str) -> str:
    """Remove the key, or any start of it, from a message (some errors quote the header)."""
    if key and key[:6] in message:
        message = message[:message.index(key[:6])] + "<key hidden>"
    return message


def generate_json(prompt: str, agent: str, calls: CallLog, validate) -> dict | None:
    """Ask the LLM for a JSON object. Returns it if `validate(obj)` passes, else None.

    validate(obj) returns an error message (str) when the answer is not usable, else None.
    """
    key = (os.environ.get("GEMINI_API_KEY") or "").strip()   # pasted keys often end in a newline
    if not key:
        calls.add(ts=pd.Timestamp.now(tz="UTC"), agent=agent, model="none",
                  prompt=prompt[:MAX_PROMPT_LOG], response="", latency_ms=0,
                  status="no_key", error="GEMINI_API_KEY is not set")
        return None
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 2048,
                                 "responseMimeType": "application/json"}}
    for model in _models():
        start = time.monotonic()
        status, error, text, obj = "ok", "", "", None
        try:
            resp = requests.post(API.format(model=model), json=body, timeout=TIMEOUT_S,
                                 headers={"x-goog-api-key": key})
            if resp.status_code in BUSY_STATUS:
                time.sleep(BUSY_WAIT_S)
                resp = requests.post(API.format(model=model), json=body, timeout=TIMEOUT_S,
                                     headers={"x-goog-api-key": key})
            if not resp.ok:
                status = "http_error"
                error = f"HTTP {resp.status_code}: {' '.join(resp.text.split())[:200]}"
            else:
                data = resp.json()
                parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                if not text:
                    status, error = "empty", f"no text (finish: {data.get('candidates')})"[:300]
                else:
                    obj = json.loads(text)
                    problem = validate(obj)
                    if problem:
                        status, error, obj = "invalid", problem, None
        except requests.Timeout:
            status, error = "timeout", f"no answer within {TIMEOUT_S} s"
        except (requests.RequestException, ValueError) as exc:
            status, error = "error", f"{type(exc).__name__}: {str(exc)[:200]}"
        error = _hide_key(error, key)
        latency = int((time.monotonic() - start) * 1000)
        calls.add(ts=pd.Timestamp.now(tz="UTC"), agent=agent, model=model,
                  prompt=prompt[:MAX_PROMPT_LOG], response=text[:MAX_PROMPT_LOG],
                  latency_ms=latency, status=status, error=error)
        log.info("LLM %s %s: %s in %d ms %s", agent, model, status, latency, error[:120])
        if obj is not None:
            return obj
    return None
