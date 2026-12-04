"""One small HTTP helper so every API call gets the same timeout and retries."""
import logging
import time

import requests

from . import config

log = logging.getLogger(__name__)

# Worth retrying: rate limit, request timeout, and server errors. Other 4xx answers
# (bad request, bad key) will not fix themselves, so we stop at once.
RETRY_STATUS = {408, 425, 429}


def _reason(resp: requests.Response) -> str:
    """Short, safe description of a failed answer: status plus the start of the body.

    Never includes the request URL with its query string, because that holds API keys.
    """
    body = " ".join((resp.text or "").split())[:160]
    return f"HTTP {resp.status_code} {resp.reason or ''}".strip() + (f" - {body}" if body else "")


def get_json(url: str, params: dict, timeout: float | None = None,
             attempts: int | None = None, backoff: float | None = None) -> dict:
    """GET a URL and return parsed JSON. Retries on network errors, 5xx, 408 and 429.

    Params are never logged because they contain API keys.
    """
    timeout = timeout or config.REQUEST_TIMEOUT_S
    attempts = attempts or config.MAX_RETRIES
    backoff = backoff or config.BACKOFF_S
    last = "no attempt"
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last = type(exc).__name__
        else:
            if resp.ok:
                try:
                    return resp.json()
                except ValueError:
                    last = f"HTTP {resp.status_code} but the body is not JSON"
            else:
                last = _reason(resp)
                if resp.status_code < 500 and resp.status_code not in RETRY_STATUS:
                    log.warning("GET %s failed, not retrying: %s", url, last)
                    break
        log.warning("GET %s failed (attempt %d/%d): %s", url, attempt, attempts, last)
        if attempt < attempts:
            time.sleep(backoff * attempt)
    raise RuntimeError(f"GET {url} failed: {last}")
