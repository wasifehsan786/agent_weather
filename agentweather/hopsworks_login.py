"""One place to log in to Hopsworks, with retries.

Why: Hopsworks sometimes answers "503 Service Temporarily Unavailable" for a few minutes
(seen on 24 Nov 2026). Without a retry, that one short outage fails the whole job.
"""
import logging
import os
import time

log = logging.getLogger("agentweather.hopsworks_login")

ATTEMPTS = 5
WAIT_S = 30.0   # waits 30 s, 60 s, 90 s, 120 s between the 5 tries


def login(attempts: int = ATTEMPTS, wait_s: float = WAIT_S):
    """Return the Hopsworks project. Raises the last error if every try fails."""
    import hopsworks  # imported here so --dry-run works without the package

    for attempt in range(1, attempts + 1):
        try:
            return hopsworks.login(
                api_key_value=os.environ["HOPSWORKS_API_KEY"],
                project=os.environ.get("HOPSWORKS_PROJECT") or None,
                host=os.environ.get("HOPSWORKS_HOST") or None,
            )
        except KeyError:
            raise  # a missing secret will not fix itself, so do not retry
        except Exception as exc:  # noqa: BLE001
            log.warning("Hopsworks login failed (attempt %d/%d): %s",
                        attempt, attempts, type(exc).__name__)
            if attempt == attempts:
                raise
            time.sleep(wait_s * attempt)


def no_statistics(fg):
    """Turn off Hopsworks' automatic statistics for a feature group, and save that setting.

    Why: with statistics on, every insert starts a PySpark job (`<name>_compute_stats`) that
    runs 3-5 minutes. With ~48 inserts a day this used the free-tier compute budget in
    November 2026. Our own EDA report covers the statistics we need, at no cost.
    """
    try:
        if fg.statistics_config.enabled:
            fg.statistics_config = False
            fg.update_statistics_config()
            log.info("Turned off automatic statistics for %s.", fg.name)
    except Exception as exc:  # noqa: BLE001 - never block a write because of this
        log.warning("Could not change statistics setting for %s: %s",
                    getattr(fg, "name", "?"), type(exc).__name__)
    return fg


READ_ATTEMPTS = 4
READ_WAIT_S = 30.0


def read_with_retry(fg, attempts: int = READ_ATTEMPTS, wait_s: float = READ_WAIT_S):
    """fg.read() with retries.

    Why: Hopsworks' query service sometimes fails for a moment ("release unlocked lock",
    "No files found that match the pattern" while a table is being rewritten). Seen on
    10-11 Dec 2026: three feature runs failed this way, while the next try minutes later worked.
    """
    for attempt in range(1, attempts + 1):
        try:
            return fg.read()
        except Exception as exc:  # noqa: BLE001
            log.warning("Reading %s failed (attempt %d/%d): %s", getattr(fg, "name", "?"),
                        attempt, attempts, str(exc)[:160])
            if attempt == attempts:
                raise
            time.sleep(wait_s * attempt)
