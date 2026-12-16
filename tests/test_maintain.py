from agentweather import maintain


class _FG:
    name = "raw_observations"

    def __init__(self, fail=()):
        self.calls, self.fail = [], set(fail)

    def _do(self, step):
        self.calls.append(step)
        if step in self.fail:
            raise OSError("HopsFS down")

    def delta_compact(self):
        self._do("compact")

    def delta_checkpoint(self):
        self._do("checkpoint")

    def delta_cleanup_metadata(self):
        self._do("cleanup")

    def delta_vacuum(self, retention_hours):
        assert retention_hours == maintain.VACUUM_HOURS
        self._do("vacuum")


def test_runs_all_steps_in_order():
    fg = _FG()
    report = maintain.maintain(fg)
    assert fg.calls == ["compact", "checkpoint", "cleanup", "vacuum"]
    assert all(report[s].startswith("ok") for s in ("compact", "checkpoint", "cleanup", "vacuum"))


def test_a_failed_step_does_not_stop_the_rest():
    fg = _FG(fail={"compact"})
    report = maintain.maintain(fg)
    assert fg.calls == ["compact", "checkpoint", "cleanup", "vacuum"]
    assert report["compact"].startswith("failed") and report["checkpoint"].startswith("ok")


def test_table_names_import_without_ml_packages():
    """Maintenance installs only requirements.txt; the modules it imports for table names
    must not need scikit-learn or joblib at import time (this broke maintenance on 12 Dec)."""
    import subprocess
    import sys

    code = ("import sys; sys.modules['joblib'] = None; sys.modules['sklearn'] = None\n"
            "from agentweather.forecast import LEDGER_FG_NAME\n"
            "from agentweather.explain import EXPLAIN_FG_NAME\n"
            "from agentweather.feature_pipeline import FEATURES_FG_NAME\n"
            "from agentweather.alerts import ALERTS_FG_NAME\n"
            "from agentweather.agents import CALL_LOG_FG, FAILURE_LOG_FG\n")
    subprocess.run([sys.executable, "-c", code], check=True)
