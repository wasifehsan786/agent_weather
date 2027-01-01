# AgentWeather

An end-to-end, serverless system that forecasts **air quality and weather for Islamabad 24 hours
ahead**, every hour, and adds an agent layer for alerts, a daily weather report and drift checks.

**Dashboard:** https://agentweather-isb.streamlit.app
**Report:** [`docs/report.md`](docs/report.md)  
**Requirements checklist:** [`docs/requirements_checklist.md`](docs/requirements_checklist.md)

Six metrics, forecast every hour for the next 24 hours:
**AQI** (US scale), **temperature**, **precipitation** (mm/h and chance of rain), **humidity**,
**UV index**, **wind** (speed and direction).

Built only on free services: Hopsworks (feature store and model registry), GitHub Actions,
LangGraph, Streamlit Community Cloud, and the OpenWeather, AQICN, Open-Meteo and Gemini APIs.

---

## How it works

```
 OpenWeather + AQICN + Open-Meteo
          |  every hour (ingest.yml)
          v
 raw_observations ----------------------- backfill: Open-Meteo history since 2023,
          |  after each ingestion          daily refill of missing hours
          v  (features.yml)
 weather_features   fused, imputed, 107 features, 24 h targets
          |
          |  daily (train.yml) -------------------------------------------+
          |    naive, Ridge, Random Forest, SARIMAX, LSTM                  |
          |    best Ridge/RF per metric -> Model Registry (if 0.5% better) |
          v                                                               |
 LangGraph agents, every hour after the features (agents.yml)             |
   load_state -> Forecast -> Alert -> [Weather Report] -> [Drift] -> save_state
          |                                                |              |
          v                                                +-- retrain ---+
 forecast_ledger, alerts, weather_reports, drift_log, agent_call_log, agent_failure_log
          |
          v
 Streamlit dashboard
```

### Pipelines

| Workflow | When | What |
|---|---|---|
| `ingest.yml` | every hour (started by an outside timer, cron-job.org; GitHub's schedule as backup) | calls the 3 APIs and saves one raw row |
| `features.yml` | after each ingestion | fuses the sources, fills short gaps, builds features and targets |
| `agents.yml` | after each feature run | runs the LangGraph graph (below) |
| `train.yml` | daily 06:23 PKT, and when the Drift Agent asks | trains and compares 5 models, updates the registry, computes SHAP |
| `backfill.yml`, `ow_history.yml` | daily | refill the last 3 days from Open-Meteo and OpenWeather history |
| `maintain.yml` | nightly, after the 02:00 PKT feature run | Delta table maintenance (compact, checkpoint, vacuum) |
| `tests.yml` | on every push | unit tests |
| `eda.yml`, `report.yml` | by hand | EDA report; all numbers used in the report |
| `keep_awake.yml` | every 4 hours | opens the dashboard like a visitor, so the free host does not put it to sleep |

### Agents (one LangGraph graph)

| Agent | Runs | Does |
|---|---|---|
| **Forecast** | every hour | loads the newest features and the model in use for each metric, forecasts the next 24 hours, writes them to the Forecast Ledger |
| **Alert** | every hour | fixed rules (US EPA AQI bands, WHO UV index, heat/cold, rain rate, Beaufort wind, humidity) check all six metrics; the LLM writes advice for the general public, sensitive groups and outdoor workers |
| **Weather Report** | daily from 06:00 PKT, and after a new alert | the LLM writes one news-style report from the forecasts and alerts |
| **Drift** | daily from 07:00 PKT | data drift (PSI of the last 7 days against the same season in earlier years, threshold 0.25) and model drift (recent error ÷ validation error, threshold 1.5); opens a GitHub issue and starts training |

The agents share state that is saved in the Forecast Ledger between runs. Every LLM call has a
**template fallback**, and its output is checked before use. Each call's prompt, response, latency
and status go to `agent_call_log`; failed calls also go to `agent_failure_log`.

### Feature store tables (Hopsworks)

| Table | Contents |
|---|---|
| `raw_observations` v1 | one row per hour, every source in its own columns |
| `weather_features` v1 | model-ready features and 24 h targets |
| `forecast_ledger` v2 | every forecast (time, metric, forecast) and the agents' shared state |
| `alerts` v2 | alerts per audience, with who wrote the text (LLM or template) |
| `weather_reports` v1 | the news-style reports |
| `drift_log` v1 | each drift check: time, metric, type, score, threshold, action |
| `agent_call_log` v1, `agent_failure_log` v1 | every LLM call, and the failed ones |
| `model_explanations` v1 | SHAP values of the models in use |

---

## Results (validation: 31 Aug to 29 Dec 2026)

| Metric | Model in use | RMSE | Naive RMSE | Better than naive |
|---|---|---|---|---|
| AQI | Ridge | 16.9 | 20.6 | 18% |
| Temperature (°C) | Random Forest | 1.45 | 1.63 | 11% |
| Rain amount (mm/h) | Ridge | 0.44 | 0.62 | 30% |
| Chance of rain (Brier) | Random Forest | 0.27 | 0.36 | 26% |
| Humidity (%) | Random Forest | 10.0 | 12.0 | 16% |
| UV index | Random Forest | 0.31 | 0.36 | 13% |
| Wind speed (m/s) | Ridge | 0.80 | 1.03 | 22% |

Full comparison with SARIMAX and the LSTM, MAE and R², the winter test and SHAP:
[report section 3](docs/report.md#3-model-choices-and-results).

---

## Run it yourself

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt                  # everything (base: requirements.txt)
cp .env.example .env                                # then fill in your keys
pytest -q                                           # no network or keys needed

python -m agentweather.ingest --dry-run             # fetch and print one row, no write
python -m agentweather.backfill --days 3 --dry-run  # check Open-Meteo history
python -m agentweather.train                        # train, compare, register
python -m agentweather.agents                       # one run of the agent graph

AW_DASHBOARD_DEMO=1 streamlit run dashboard/app.py  # dashboard with demo data, no keys
```

To use another city, set `AW_CITY`, `AW_LAT`, `AW_LON` and `AW_TZ` (see `agentweather/config.py`).

### Secrets (GitHub: Settings > Secrets and variables > Actions)

`OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`,
`HOPSWORKS_HOST`, `GEMINI_API_KEY`. The dashboard needs only the three `HOPSWORKS_*` values
(in Streamlit's secrets).

---

## Layout

```
agentweather/
  config.py, http.py        city, settings, HTTP with retries (keys never logged)
  sources.py                fetch and parse OpenWeather, AQICN, Open-Meteo
  ingest.py                 hourly raw ingestion
  backfill.py, ow_history.py history and daily refill
  features.py               fusion, imputation, features, targets
  feature_pipeline.py       raw table -> weather_features
  eda.py                    EDA report
  train.py                  naive, Ridge, Random Forest, registry
  sarimax.py, lstm.py       statistical and deep-learning families
  explain.py                SHAP
  forecast.py               Forecast Agent and Forecast Ledger
  alerts.py, report.py      Alert Agent rules, Weather Report Agent
  drift.py                  Drift Agent
  llm.py                    LLM calls, validation, call log
  state.py, graph.py        shared state and the LangGraph graph
  agents.py                 entry point for the agents workflow
  hopsworks_login.py        login, reads and settings with retries
  maintain.py               Delta table maintenance
  report_stats.py           numbers for the report
dashboard/                  Streamlit app (app.py, data.py, demo.py)
tests/                      unit tests
docs/
  report.md                 final report
  issues_and_fixes.md       every issue, its evidence and fix
  model_results.md          model results per training run
  report_numbers/           the numbers used in the report
.github/workflows/          all pipelines (see the table above)
```
