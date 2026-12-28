"""The four agents as nodes of one LangGraph graph, sharing state through the Forecast Ledger.

    load_state -> forecast -> alert -> [report]? -> [drift]? -> save_state

  load_state : read the recent Forecast Ledger, including the state the last run saved
  forecast   : Forecast Agent  - 24 h ahead forecasts (saved to the ledger in save_state)
  alert      : Alert Agent     - fixed hazard rules, texts for three audiences
  report     : Weather Report Agent - only when due (daily, or after a new alert)
  drift      : Drift Agent     - only when due (daily): data + model drift, drift log, actions
  save_state : ONE Forecast Ledger write: this run's forecasts + the new shared state;
               then the LLM call logs

A node that fails is recorded in the state's errors and the graph goes on, so one failing
agent never stops the others or the logs.

  python -m agentweather.graph        (same as python -m agentweather.agents)
"""
import logging
import sys
from typing import Any, TypedDict

import pandas as pd
from dotenv import load_dotenv

from . import config

log = logging.getLogger("agentweather.graph")


class AgentState(TypedDict, total=False):
    now: pd.Timestamp
    shared: dict              # state saved by the previous run (read from the ledger)
    ledger: Any               # recent Forecast Ledger rows (DataFrame)
    forecasts: Any            # this run's forecasts (DataFrame)
    window: Any               # the next 24 hours of forecasts (DataFrame)
    alerts: Any               # this run's alerts (DataFrame)
    report_reason: str | None
    report: Any
    drift_action: dict | None
    errors: list[str]


def build_graph(ctx: dict):
    """ctx holds what is not state: the Hopsworks project, feature store and the call log."""
    from langgraph.graph import END, START, StateGraph

    from . import agents, forecast, state

    def guarded(name, fn):
        def node(s: AgentState) -> dict:
            try:
                return fn(s) or {}
            except Exception as exc:  # noqa: BLE001 - record it, let the graph continue
                log.exception("%s failed.", name)
                return {"errors": s.get("errors", []) + [f"{name}: {type(exc).__name__}"]}
        return node

    def load_state(s):
        fs, now = ctx["fs"], s["now"]
        ledger = agents.read_since(fs, (forecast.LEDGER_FG_NAME, forecast.LEDGER_FG_VERSION),
                                   "base_ts", now - pd.Timedelta(hours=30))
        if ledger.empty and forecast.migrate_ledger(fs):
            ledger = agents.read_since(
                fs, (forecast.LEDGER_FG_NAME, forecast.LEDGER_FG_VERSION), "base_ts",
                now - pd.Timedelta(hours=30))
        shared = state.load(ledger)
        log.info("Loaded shared state from the Forecast Ledger: %s",
                 sorted(shared) if shared else "none yet")
        return {"ledger": ledger, "shared": shared}

    def forecast_node(s):
        return {"forecasts": forecast.run(ctx["project"], s["now"], save=False)}

    def alert_node(s):
        rows, window = agents.run_alerts(ctx["fs"], s["now"], ctx["calls"], s.get("ledger"),
                                         s.get("forecasts"), s.get("shared", {}))
        return {"alerts": rows, "window": window,
                "report_reason": agents.report_reason(s["now"], rows, s.get("shared", {}))}

    def report_node(s):
        return {"report": agents.run_report(ctx["fs"], s["now"], ctx["calls"], s["window"],
                                            s.get("alerts"), s["report_reason"])}

    def drift_node(s):
        _, action = agents.run_drift(ctx["project"], ctx["fs"], s["now"], s.get("shared", {}))
        return {"drift_action": action}

    def save_state(s):
        now, old = s["now"], s.get("shared", {})
        new = dict(old)
        if s.get("alerts") is not None:
            new["alerts"] = state.alerts_state(s["alerts"], now)
        if s.get("report") is not None:
            new["last_report"] = now.isoformat()
        if s.get("drift_action") is not None:
            new["last_drift_check"] = now.isoformat()
            if s["drift_action"].get("retrain"):
                new["last_retrain"] = now.isoformat()
        new["last_run"] = now.isoformat()
        new["errors"] = s.get("errors", [])
        # one write: this run's forecasts and the new shared state together
        rows = [state.to_row(new, config.CITY.name, now)]
        if s.get("forecasts") is not None and len(s["forecasts"]):
            rows.insert(0, s["forecasts"])
        forecast.write_ledger(ctx["fs"], pd.concat(rows, ignore_index=True))
        agents.write_call_logs(ctx["fs"], ctx["calls"])
        log.info("Saved shared state to the Forecast Ledger.")
        return {}

    def after_alert(s):
        if s.get("window") is not None and s.get("report_reason"):
            return "report"
        return "drift" if agents.drift_due(s["now"], s.get("shared", {})) else "save_state"

    def after_report(s):
        return "drift" if agents.drift_due(s["now"], s.get("shared", {})) else "save_state"

    g = StateGraph(AgentState)
    g.add_node("load_state", guarded("load_state", load_state))
    g.add_node("forecast", guarded("Forecast Agent", forecast_node))
    g.add_node("alert", guarded("Alert Agent", alert_node))
    g.add_node("report", guarded("Weather Report Agent", report_node))
    g.add_node("drift", guarded("Drift Agent", drift_node))
    g.add_node("save_state", guarded("save_state", save_state))
    g.add_edge(START, "load_state")
    g.add_edge("load_state", "forecast")
    g.add_edge("forecast", "alert")
    g.add_conditional_edges("alert", after_alert, ["report", "drift", "save_state"])
    g.add_conditional_edges("report", after_report, ["drift", "save_state"])
    g.add_edge("drift", "save_state")
    g.add_edge("save_state", END)
    return g.compile()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv()

    from .hopsworks_login import login
    from .llm import CallLog

    project = login()
    ctx = {"project": project, "fs": project.get_feature_store(), "calls": CallLog()}
    final = build_graph(ctx).invoke({"now": pd.Timestamp.now(tz="UTC").floor("s"),
                                     "errors": []})
    if final.get("errors"):
        log.error("Finished with errors: %s", final["errors"])
        return 1
    log.info("All agents finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
