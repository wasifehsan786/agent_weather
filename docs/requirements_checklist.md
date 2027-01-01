# Requirements checklist

Every requirement of the project brief, and where it is met. Report sections refer to
[`docs/report.md`](report.md); issue numbers (#) to [`docs/issues_and_fixes.md`](issues_and_fixes.md).

## Feature pipeline

| Requirement | Where |
|---|---|
| Fetch raw weather and pollutant data (OpenWeather, AQICN, and more) | `agentweather/sources.py`, `ingest.py`; report 1.1 |
| Fuse and time-align sources into one record per timestamp | `features.py` (`to_grid`, `fuse`, source priority); report 2.1 |
| Impute missing values with a documented strategy | `features.py` (`impute`), daily refill in `backfill.py`; report 2.2-2.3 |
| Time features and derived features (rate of change, rolling averages) | `features.py`; report 3.1 |
| Store features and raw observations in the Hopsworks Feature Store | `raw_observations`, `weather_features` |
| Run every hour | `.github/workflows/ingest.yml` → `features.yml` |

## Historical backfill

| Requirement | Where |
|---|---|
| Same feature pipeline for past dates | `backfill.py`, `ow_history.py`, `feature_pipeline.py --full`; history from 1 Jan 2023 |
| Targets = observations shifted 24 hours ahead | `features.py` (`targets`); report 2.4 |
| Newest 24 hours (no target) used for forecasting only | `has_target = 0`; report 2.4 |

## Training pipeline

| Requirement | Where |
|---|---|
| Fetch features and targets from the Feature Store | `train.py` |
| At least three model families: statistical, classical ML, deep learning | SARIMAX (`sarimax.py`), Ridge and Random Forest (`train.py`), LSTM (`lstm.py`); report 3.2 |
| Time-based train/validation split | last 120 days, 24 h gap; report 3.1 |
| Compare every model with the naive 24-hours-ago baseline | report 3.3 |
| RMSE, MAE and R² for each metric | report 3.3; `docs/report_numbers/training_30dec/metrics.csv` |
| Store models in the Model Registry, replace only when better on validation | `train.register_all` (same window, ≥ 0.5% better); report 3.7 |
| Run daily and when the Drift Agent asks | `train.yml` (daily cron + `workflow_dispatch` from `agents.yml`); report 5.6 |

## Agentic layer

| Requirement | Where |
|---|---|
| Four agents as nodes in one LangGraph graph | `graph.py`; report 5.1 |
| Shared state saved in the Forecast Ledger between runs | `state.py`, `_agent_state` rows in `forecast_ledger` |
| Forecast Agent: latest features + best model, 24 h forecast per metric, saved, passed on, hourly after ingestion | `forecast.py`; report 5.2 |
| Alert Agent: fixed rules on all six metrics, alerts for general public, sensitive groups, outdoor workers | `alerts.py` (`RULES`); report 5.3-5.4 |
| Weather Report Agent: one news-style report, daily and after a new alert | `report.py`; report 5.4 |
| Drift Agent: detect drift, alert the team, trigger training above a threshold | `drift.py`, GitHub issue #1, `agents.yml`; report 5.6 |
| Data drift (live vs training features) and model drift (recent error vs validation error) | `drift.data_drift`, `drift.model_drift`; report 5.6 |
| Alert and Weather Report agents use an LLM with proper fallbacks | `llm.py` (3 models, answer checks), templates in `alerts.py` and `report.py`; report 5.4-5.5 |

## Logging and monitoring

| Requirement | Where |
|---|---|
| Forecast Ledger: every forecast with time, metric, forecast | `forecast_ledger` v2 |
| Agent call log: prompt, response, latency, status of every LLM call | `agent_call_log` |
| Failure log for failed calls | `agent_failure_log` |
| Drift log: time, metric, drift type, score, threshold, action | `drift_log` |
| All logs in the Feature Store | all of the above are Hopsworks feature groups |

## CI/CD

| Requirement | Where |
|---|---|
| GitHub Actions runs the feature and ingestion script every hour | `ingest.yml` (outside timer + GitHub schedule), `features.yml` |
| Training daily and when drift is detected | `train.yml` |
| Tests on every push | `tests.yml` |

## Dashboard — https://agentweather-isb.streamlit.app

| Requirement | Where (tab) |
|---|---|
| Deployed on a free host | Streamlit Community Cloud; kept awake by `keep_awake.yml` |
| 24-hour forecasts for all six metrics and the news-style report | Weather report |
| Agent Activity panel with alerts | Agent activity |
| EDA | EDA |
| SHAP/LIME explanations | Models & explanations |
| Drift events and metrics | Drift |
| Failed agent calls | Agent activity (language model calls, failed calls) |

## Advanced analytics

| Requirement | Where |
|---|---|
| Thorough EDA on each metric before modelling | `eda.py`, `eda.yml`; dashboard EDA tab |
| Explain models with SHAP | `explain.py`; report 3.8 |
| Alerts for hazardous levels across all metrics | `alerts.RULES`: AQI, temperature (heat and cold), rain, humidity (dry and muggy heat), UV, wind |

## Final submission

| Requirement | Where |
|---|---|
| GitHub repository with an end-to-end automated system and a working agentic layer | this repository |
| URL of the public dashboard | README and report |
| Report: data sources, imputation, model choices, issues and fixes, agent performance (alert quality, drift detection, LLM call failures) | `docs/report.md` sections 1-5 |
