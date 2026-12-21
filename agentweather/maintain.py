"""Delta table maintenance for our feature groups. Runs on the GitHub machine, not on Hopsworks.

Why: every insert from Python adds one commit to the Delta log, and delta-rs (the Python
writer) never writes checkpoints. Opening the table therefore replays every commit since the
start, so each save got slower: by December 2026 storing ONE hourly row took 15-24 minutes.

What it does, per feature group, in this order (as the Hopsworks docs advise):
  1. compact   - merge the many small data files into a few big ones
  2. checkpoint - snapshot the log, so readers stop replaying every commit
  3. cleanup   - delete log entries the checkpoint covers (older than the 30-day log retention)
  4. vacuum    - delete data files no longer used and older than VACUUM_HOURS

All of it uses delta-rs on this machine, so it starts no Hopsworks job and costs no
Hopsworks compute.

  python -m agentweather.maintain
"""
import argparse
import logging
import sys
import time

from dotenv import load_dotenv

from . import config

log = logging.getLogger("agentweather.maintain")

VACUUM_HOURS = 168  # keep 7 days of old files, so time travel over the last week still works


def file_count(fg):
    """Number of active data files, or None if this client version cannot tell."""
    try:
        return fg._feature_group_engine._delta_maintenance_state(fg)["active_files"]
    except Exception:  # noqa: BLE001 - a private helper; only used for the log
        return None


def maintain(fg, vacuum_hours: int = VACUUM_HOURS, count_files: bool = False) -> dict:
    """Run the four steps on one feature group. A failed step is logged and the rest still run.

    Counting files re-reads the whole table (about 5 minutes each time), so it is off by
    default; turn it on with --count-files when you want the numbers.
    """
    report = {"name": fg.name}
    if count_files:
        report["files_before"] = file_count(fg)
    steps = [
        ("compact", lambda: fg.delta_compact()),
        ("checkpoint", lambda: fg.delta_checkpoint()),
        ("cleanup", lambda: fg.delta_cleanup_metadata()),
        ("vacuum", lambda: fg.delta_vacuum(retention_hours=vacuum_hours)),
    ]
    for step, call in steps:
        start = time.monotonic()
        try:
            call()
            report[step] = f"ok ({time.monotonic() - start:.0f} s)"
        except Exception as exc:  # noqa: BLE001
            report[step] = f"failed: {type(exc).__name__}: {str(exc)[:200]}"
        log.info("%s %s: %s", fg.name, step, report[step])
    if count_files:
        report["files_after"] = file_count(fg)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count-files", action="store_true",
                        help="log the number of data files before and after (slow)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv()

    from .agents import CALL_LOG_FG, FAILURE_LOG_FG
    from .alerts import ALERTS_FG_NAME, ALERTS_FG_VERSION
    from .drift import DRIFT_FG_NAME, DRIFT_FG_VERSION
    from .report import REPORTS_FG_NAME, REPORTS_FG_VERSION
    from .explain import EXPLAIN_FG_NAME, EXPLAIN_FG_VERSION
    from .feature_pipeline import FEATURES_FG_NAME, FEATURES_FG_VERSION
    from .forecast import LEDGER_FG_NAME, LEDGER_FG_VERSION
    from .hopsworks_login import login, no_statistics

    fs = login().get_feature_store()
    reports = []
    for name, version in [(config.RAW_FG_NAME, config.RAW_FG_VERSION),
                          (FEATURES_FG_NAME, FEATURES_FG_VERSION),
                          (LEDGER_FG_NAME, LEDGER_FG_VERSION),
                          (EXPLAIN_FG_NAME, EXPLAIN_FG_VERSION),
                          (ALERTS_FG_NAME, ALERTS_FG_VERSION),
                          CALL_LOG_FG, FAILURE_LOG_FG,
                          (REPORTS_FG_NAME, REPORTS_FG_VERSION),
                          (DRIFT_FG_NAME, DRIFT_FG_VERSION)]:
        try:
            fg = fs.get_feature_group(name, version=version)
        except Exception as exc:  # noqa: BLE001 - a table that does not exist yet
            log.info("Skipping %s: %s", name, type(exc).__name__)
            continue
        if fg is None:
            continue
        reports.append(maintain(no_statistics(fg), count_files=args.count_files))
    for r in reports:
        log.info("SUMMARY %s", r)
    failed = [r["name"] for r in reports
              if any(str(r.get(s, "")).startswith("failed") for s in ("compact", "checkpoint"))]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
