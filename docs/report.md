# AgentWeather: final report

24-hour-ahead forecasts of air quality and weather for **Islamabad** (33.68 N, 73.05 E), with an
agent layer for alerts, a daily weather report and drift checks.

- Repository: https://github.com/wasifehsan786/agent_weather
- Dashboard: https://agentweather-isb.streamlit.app

All numbers in this report come from the stored data. They can be re-computed at any time with
the **Report numbers** workflow (GitHub Actions, `python -m agentweather.report_stats`). The copy
used for this report is in [`docs/report_numbers/`](report_numbers/).

**Contents**

1. [Data sources](#1-data-sources)
2. [Fusion and imputation](#2-fusion-and-imputation)
3. [Model choices and results](#3-model-choices-and-results)
4. [Issues and fixes](#4-issues-and-fixes)
5. [Agent performance](#5-agent-performance)

---

## 1. Data sources

### 1.1 The three sources

| Source | What we take | Key needed | Live | History |
|---|---|---|---|---|
| **OpenWeather** | temperature, humidity, pressure, wind speed and direction, clouds, rain (1 h), pollution (PM2.5, PM10, NO2, O3, SO2, CO, index 1-5) | yes (free) | every hour | pollution only (free history endpoint, from Nov 2020) |
| **AQICN** (World Air Quality Index) | station AQI and its PM2.5, PM10, NO2, O3, SO2, CO sub-indices | yes (free token) | every hour | none |
| **Open-Meteo** | temperature, humidity, precipitation, wind speed and direction, **UV index**, **US AQI**, PM2.5, PM10 | no | every hour | weather and air quality, hourly |

Each source is stored in its **own columns** in the raw table (`ow_`, `aq_`, `om_` prefixes), so
nothing is lost before fusion and the sources can be compared later. A failing source does not
stop the run: its columns stay empty and its flag (`ow_ok`, `aq_ok`, `om_ok`) is set to 0, so API
downtime is recorded in the data itself. Open-Meteo weather and Open-Meteo air quality are two
separate services; if one fails, the other is still kept.

### 1.2 How the data is collected

| Step | When | What it does |
|---|---|---|
| Hourly ingestion | every hour at :00 | calls the three APIs and saves one raw row per hour to the Hopsworks feature group `raw_observations` |
| History backfill | once, then daily | Open-Meteo hourly history from **1 Jan 2023**; the daily run also fills any hour that is missing |
| OpenWeather pollution history | once, then daily | fills the OpenWeather pollution columns for past hours (live values are never overwritten) |
| Feature pipeline | after every ingestion | rebuilds the features for the newest hours and saves them to `weather_features` |

The hourly run is started by an outside free timer (cron-job.org) through the GitHub API.
GitHub's own hourly schedule stays on as a backup (see 1.4 for why).

### 1.3 What is stored (30 Dec 2026)

| | Hours |
|---|---|
| Total hours in the raw table (1 Jan 2023 to 30 Dec 2026) | **35,021** |
| From the history backfill | 34,212 |
| From the live hourly run (since 15 Nov 2026) | 809 |
| Hours missing from the table | **0** |

There is one row for every hour of the four years. History gives the models enough seasons to
learn from. The live rows are what the system forecasts from every hour.

### 1.4 How reliable the live collection was

Live period: 15 Nov 2026 08:00 to 30 Dec 2026 04:00 UTC = 1,077 hours.

| | Value |
|---|---|
| Live hours saved | 809 of 1,077 (75.1%) |
| Live hours missing | 268 |
| ...of which 15 to 26 Nov (GitHub's own hourly schedule) | 236 |
| ...of which 2 and 3 Dec | 30 |
| ...all other days | 2 |
| Missing live hours since 4 Dec | **2 of about 629 (99.7% saved)** |

Most missing hours come from the first 11 days. GitHub's own hourly schedule started only 2 to 4
runs a day instead of 24. From 26 Nov an outside timer starts every run, and since then almost
every hour arrives. On 2 Dec only 6 runs were started, while the Hopsworks budget problem was
being fixed. On 3 Dec, 8 runs failed in a row because of a Hopsworks storage outage. Both are in
section 4.

**No missing hour is left as a hole.** The daily backfill puts Open-Meteo history into every hour
that the live run missed, so the training and forecasting data stay continuous.

When a live run did work, each API answered this often:

| Source | Calls that worked (live hours) |
|---|---|
| OpenWeather | 99.75% |
| AQICN | 100% |
| Open-Meteo | 97.16% |

### 1.5 Do the sources agree?

Compared on the same live hours (about 785 hours each):

| Quantity | Source A | Source B | Mean A | Mean B | Mean difference | Correlation |
|---|---|---|---|---|---|---|
| Temperature (°C) | OpenWeather | Open-Meteo | 12.81 | 11.65 | 1.41 | **0.93** |
| Humidity (%) | OpenWeather | Open-Meteo | 69.61 | 70.27 | 9.75 | 0.61 |
| Wind speed (m/s) | OpenWeather | Open-Meteo | 1.49 | 1.43 | 0.83 | 0.07 |
| Rain (mm/h) | OpenWeather | Open-Meteo | 0.06 | 0.02 | 0.06 | 0.28 |
| AQI | AQICN | Open-Meteo (US AQI) | 112.97 | 141.49 | 76.31 | **0.17** |
| PM2.5 (µg/m³) | OpenWeather | Open-Meteo | 126.28 | 57.36 | 74.66 | 0.43 |

What this means:

- **Temperature agrees well.** The sources measure the same thing.
- **Wind and rain agree poorly hour by hour.** Islamabad's winter wind is light (about 1.5 m/s),
  so small differences in where and how wind is measured matter a lot. Rain is mostly zero, so the
  correlation is driven by a few wet hours.
- **Air quality disagrees a lot.** AQICN reports one station; Open-Meteo is a model for the whole
  grid cell. On average Open-Meteo's US AQI is about 28 points higher than AQICN, and OpenWeather's
  PM2.5 is more than twice Open-Meteo's. The correlation between the two AQI series is only 0.17.

This disagreement decided how we fuse the sources (section 2.1).

---

## 2. Fusion and imputation

The feature pipeline (`agentweather/features.py`) turns the raw table into one model-ready row per
hour in six steps: grid, fuse, impute, time features, derived features, targets. Steps 1-3 are the
cleaning steps and are described here.

### 2.1 Fusion: one value per metric (source priority)

The brief allows averaging, source priority, or keeping both sources. We use **source priority**:
for every metric there is an ordered list of sources and the first one with a value wins.

| Metric | First choice | Backup | Why |
|---|---|---|---|
| AQI (US scale) | Open-Meteo | none | see below |
| PM2.5, PM10 | Open-Meteo | none | see below |
| UV index | Open-Meteo | none | the only source with UV |
| Temperature | OpenWeather | Open-Meteo | sources agree; backup fills OpenWeather outages |
| Rain (mm/h) | OpenWeather | Open-Meteo | same |
| Humidity | OpenWeather | Open-Meteo | same |
| Wind speed and direction | OpenWeather | Open-Meteo | same |

**Why air quality uses Open-Meteo only.** We first mixed sources (AQICN live, Open-Meteo in the
history). The EDA on 25 Nov showed that this makes the target jump between two different scales: the
models would learn on Open-Meteo values and then forecast from AQICN values. Averaging would not fix
this, because the two sources differ by about 28 AQI points on average and barely move together
(correlation 0.17). Only Open-Meteo has both history **and** live air quality, so using it alone
keeps training and forecasting on the **same scale**. AQICN and OpenWeather pollution stay in the
raw table for comparison.

**Why averaging was not used for weather.** OpenWeather and Open-Meteo agree on temperature, so an
average would change little. For wind and rain they disagree hour by hour, and an average would mix
two different measurements into a value that neither source reported. Priority keeps one consistent
source and still uses the second one when the first is down.

**How often the backup was used.** In the 809 live hours, OpenWeather was empty in only **2 hours**;
in those hours temperature, rain, humidity and wind came from Open-Meteo.

**Wind direction** is an angle (359° and 1° are neighbours), so it is turned into two smooth numbers,
sin and cos, before modelling. The forecast angle is turned back into degrees at the end.

### 2.2 Imputation strategy

Missing values have three causes: an hour that the live run missed, an API that failed in a live
run, or a sensor gap. The strategy, in order:

1. **Fill from history first (refill).** Every day, the backfill takes Open-Meteo history for the
   last 3 days and fills hours that are missing and Open-Meteo values that are empty. A value that
   is already there is never overwritten. The same is done for OpenWeather pollution history. This
   uses real measurements, so it is better than any guess.
2. **Grid.** The raw table is put on a full hourly grid, so any hour that is still missing becomes
   an explicit empty row instead of silently disappearing.
3. **Short gaps: time interpolation.** After fusion, a gap of **at most 6 hours** is filled by
   straight-line interpolation in time between the value before and the value after.
   Only gaps that have a value on **both** sides are filled. Nothing is extrapolated at the end of the
   table.
4. **Long gaps stay empty.** A gap longer than 6 hours is not filled, because a straight line over a
   long gap would invent a day-night cycle that never happened. Such a row is marked
   `is_complete = 0` and is not used for training.
5. **Physical limits.** After filling, values are clipped to possible ranges (AQI, rain, UV, wind and
   PM ≥ 0, humidity 0-100%).
6. **Audit columns.** Each row stores `n_imputed` (how many metrics were filled in that hour) and
   `is_complete`, so filled rows can always be found.

**Why 6 hours.** Most outages were one run or a few runs. Six hours is short enough that weather
and air quality change smoothly within it, and long enough to cover a typical API or Hopsworks
outage.

### 2.3 How much was imputed

After the daily refill (step 1), almost nothing was left for interpolation:

| Metric | Empty after fusion (hours) | Filled by interpolation | Left empty |
|---|---|---|---|
| AQI | 21 | 21 | 0 |
| PM2.5 | 21 | 21 | 0 |
| PM10 | 21 | 21 | 0 |
| UV index | 21 | 21 | 0 |
| Temperature | 0 | 0 | 0 |
| Rain | 0 | 0 | 0 |
| Humidity | 0 | 0 | 0 |
| Wind speed and direction | 0 | 0 | 0 |

- Only **21 of 35,021 hours (0.06%)** needed interpolation, all in the Open-Meteo air-quality
  columns (AQI, PM, UV come from the same Open-Meteo air service, so they fail together).
- **No gap was longer than 6 hours** after the refill, so **100% of hours are complete** and usable.
- The weather metrics needed no interpolation at all, because OpenWeather and Open-Meteo back each
  other up.

The imputation therefore has almost no effect on the model results; the real measurements from the
refill do the work.

### 2.4 Targets

The target for each metric is the **same metric 24 hours later** (the row is shifted 24 hours ahead).
Rain is forecast twice: as an amount (mm/h) and as a yes/no chance (rain ≥ 0.1 mm/h). The newest 24
hours have no target yet (`has_target = 0`); they are used only for forecasting, never for training.
The naive baseline is the value 24 hours earlier, i.e. "tomorrow at this hour = today at this hour".

---

## 3. Model choices and results

### 3.1 Set-up

| | |
|---|---|
| What is forecast | each metric **24 hours ahead**, from every hour |
| Inputs | 107 features: the 10 base measurements (AQI, PM2.5, PM10, temperature, rain, humidity, UV, wind speed, wind sin/cos), their lags (1, 3, 6, 24 h), rate of change (1, 3 h), rolling means (6, 24 h) and 24 h rolling spread, and hour, weekday, month and season (sin/cos) |
| Training data | 32,071 hours, 2 Jan 2023 to 30 Aug 2026 |
| Validation data | 2,881 hours, 31 Aug to 29 Dec 2026 (the **last 120 days**) |
| Split | by time only, never shuffled. A **24-hour gap** between training and validation, so no training target reaches into the validation period |
| Baseline | **naive**: the value 24 hours earlier ("tomorrow at this hour = now") |
| Scores | RMSE, MAE and R² on the original scale; **skill** = how much lower the RMSE is than naive |

Every model is scored on **exactly the same validation hours**. Features only look at the past
(a row at hour t uses data up to t), and this is checked in the tests.

Rain is forecast in two ways: the amount (mm/h) and a yes/no **probability** of rain (≥ 0.1 mm/h,
scored with the Brier score, which is the RMSE of a probability). Wind direction is forecast as sin
and cos and turned back into degrees.

### 3.2 The four model families

| Family | Model | Settings | Why this model |
|---|---|---|---|
| Baseline | Naive (24 h persistence) | none | the bar every model must clear |
| **Statistical** | SARIMAX, one per metric | (1,0,1)(1,1,1,24): a daily season of 24 hours; fitted on the last 60 days of training; a Kalman filter then forecasts 24 h ahead from every validation hour using only data up to that hour | the classic model for a series with a daily rhythm |
| **Classical ML** | Ridge regression (logistic regression for rain yes/no) | features standardised; strength chosen by cross-validation from 0.1 to 1000 | fast, stable, easy to explain; handles many correlated lag features |
| **Classical ML** | Random Forest | 150 trees, at least 5 hours per leaf, 33% of features per split | picks up non-linear effects (e.g. inversions, rain thresholds) |
| **Deep learning** | LSTM (PyTorch), one network for all metrics | the last 48 hours of the base measurements plus time features; 64 hidden units; early stopping on the last 10% of the training period | learns patterns across a sequence of hours |

The full comparison runs **every day** (and when the Drift Agent asks). Only Ridge and Random Forest
are put into the registry and used by the Forecast Agent; see 3.5 for why.

### 3.3 Results (training run of 30 Dec 2026)

**RMSE** (lower is better; skill against naive in brackets; best in bold):

| Metric | Naive | Ridge | Random Forest | SARIMAX | LSTM | Best |
|---|---|---|---|---|---|---|
| AQI | 20.625 | **16.929 (+18%)** | 17.562 (+15%) | 21.059 (-2%) | 16.971 (+18%) | Ridge |
| Temperature (°C) | 1.626 | 1.472 (+9%) | **1.452 (+11%)** | 2.811 (-73%) | 1.737 (-7%) | Random Forest |
| Rain amount (mm/h) | 0.621 | **0.437 (+30%)** | 0.440 (+29%) | 0.451 (+27%) | 0.439 (+29%) | Ridge |
| Humidity (%) | 11.997 | 10.089 (+16%) | 10.043 (+16%) | 10.837 (+10%) | **9.954 (+17%)** | LSTM |
| UV index | 0.361 | 0.332 (+8%) | **0.313 (+13%)** | 0.864 (-140%) | 0.374 (-4%) | Random Forest |
| Wind speed (m/s) | 1.026 | 0.796 (+22%) | 0.800 (+22%) | **0.780 (+24%)** | 0.810 (+21%) | SARIMAX |
| Wind direction (sin) | 0.798 | **0.616 (+23%)** | 0.623 (+22%) | 0.707 (+11%) | 0.620 (+22%) | Ridge |
| Wind direction (cos) | 0.613 | 0.472 (+23%) | **0.471 (+23%)** | 0.490 (+20%) | 0.471 (+23%) | Random Forest |
| Rain yes/no (probability) | 0.357 | **0.264 (+26%)** | 0.266 (+26%) | - | 0.265 (+26%) | Ridge |

**MAE** (lower is better):

| Metric | Naive | Ridge | Random Forest | SARIMAX | LSTM | Best |
|---|---|---|---|---|---|---|
| AQI | 15.549 | **13.391** | 13.789 | 17.771 | 13.442 | Ridge |
| Temperature (°C) | 1.134 | 1.114 | **1.048** | 2.344 | 1.281 | Random Forest |
| Rain amount (mm/h) | **0.135** | 0.152 | 0.154 | 0.167 | 0.139 | Naive |
| Humidity (%) | 8.044 | 7.000 | **6.979** | 8.137 | 7.030 | Random Forest |
| UV index | 0.127 | 0.149 | **0.118** | 0.454 | 0.191 | Random Forest |
| Wind speed (m/s) | 0.776 | 0.636 | 0.644 | **0.617** | 0.654 | SARIMAX |
| Wind direction (sin) | 0.581 | 0.520 | **0.518** | 0.618 | 0.521 | Random Forest |
| Wind direction (cos) | 0.420 | 0.358 | 0.344 | 0.388 | **0.337** | LSTM |
| Rain yes/no (probability) | 0.127 | 0.128 | 0.143 | - | **0.127** | LSTM |

**R²** (higher is better):

| Metric | Naive | Ridge | Random Forest | SARIMAX | LSTM | Best |
|---|---|---|---|---|---|---|
| AQI | 0.478 | **0.648** | 0.621 | 0.455 | 0.646 | Ridge |
| Temperature (°C) | 0.935 | 0.947 | **0.948** | 0.805 | 0.926 | Random Forest |
| Rain amount (mm/h) | -0.963 | **0.027** | 0.015 | -0.038 | 0.020 | Ridge |
| Humidity (%) | 0.421 | 0.591 | 0.595 | 0.528 | **0.602** | LSTM |
| UV index | 0.951 | 0.958 | **0.963** | 0.718 | 0.947 | Random Forest |
| Wind speed (m/s) | -0.696 | -0.020 | -0.032 | **0.019** | -0.057 | SARIMAX |
| Wind direction (sin) | -0.434 | **0.145** | 0.128 | -0.125 | 0.136 | Ridge |
| Wind direction (cos) | 0.030 | 0.425 | **0.427** | 0.380 | 0.426 | Random Forest |
| Rain yes/no (probability) | -0.637 | **0.102** | 0.093 | - | 0.099 | Ridge |

For rain yes/no, R² is about 0.1 for every model; SARIMAX does not forecast probabilities. Full files: [`docs/report_numbers/training_30dec/`](report_numbers/training_30dec/).

### 3.4 What the results show

- **Every metric is forecast better than naive.** The best model lowers the RMSE by 11-30%:
  AQI 18%, temperature 11%, humidity 17%, UV 13%, wind 22-24%, rain amount 30%, rain chance 26%.
- **Ridge and Random Forest win or are within 2% of the winner on every metric.** They use month,
  lag and rolling features, so they adapt to the change from summer to winter in the validation
  period.
- **The LSTM is close but rarely ahead.** It ties Ridge on AQI (16.97 vs 16.93) and is best on
  humidity by under 1%. Early stopping picked epoch 3 of 30: its stopping check (the end of the
  training period, summer) differs from the validation period (autumn and early winter).
- **SARIMAX is the weakest.** It is much worse than naive for temperature (−73%) and UV (−140%).
  Its parameters are fitted on the last 60 days of training (July-August) and stay fixed, so it keeps
  forecasting a summer daily cycle into the winter. It does best on wind speed, by 2%, where there is
  little daily rhythm to get wrong.
- **Naive is hard to beat on typical error.** Its MAE is the lowest of all for rain amount (most
  hours are dry, and "dry again tomorrow" is usually right), and lower than Ridge for UV. The models reduce the **big
  misses** (RMSE) more than the typical error (MAE).
- **Rain amount and wind speed are close to unpredictable 24 h ahead** (R² about 0 for every
  model). The models mostly forecast the usual value. For rain, the **probability** is the more
  useful forecast, and it is the one used for the dashboard and alerts.
- **Temperature and UV are easy** (R² 0.95-0.96), because the daily cycle explains most of the
  variation. **AQI and humidity are medium** (R² 0.60-0.65).

### 3.5 Why only Ridge and Random Forest are deployed

The Forecast Agent runs **every hour** on a free GitHub runner. Ridge and Random Forest load in
seconds from the registry and need only scikit-learn. SARIMAX would need to re-run its filter over
the series every hour, and the LSTM would need PyTorch (a large install) in every hourly run. Where
they win, the gain over the best Ridge/RF model is small (LSTM humidity 0.9%, SARIMAX wind speed
2.0%), and a small gain is not worth a slower, more fragile hourly run. They stay in the **daily
comparison**, so if one of them starts to win clearly, it shows up in the training report.

### 3.6 Winter test (1 Nov 2025 to 28 Feb 2026)

Winter is Islamabad's bad-air season, so the same comparison was also run on **last winter**
(training data up to 30 Oct 2025 only). In that window the mean AQI was 133 and 40% of hours were
above 150 (unhealthy).

| Model | AQI RMSE | AQI MAE | AQI R² |
|---|---|---|---|
| Naive | 14.6 | **10.3** | 0.68 |
| Ridge | 13.5 | 10.6 | 0.73 |
| Random Forest | 14.2 | 11.3 | 0.70 |
| SARIMAX | 14.6 | 10.7 | 0.68 |
| LSTM | **13.3** | 10.5 | **0.73** |

In winter, AQI stays high for days, so "same as yesterday" is already a strong forecast (R² 0.68).
The models gain only 2-9% RMSE over naive. **No single family wins every season**: Ridge is best for
AQI in the main test and the LSTM in winter. This is one reason the comparison runs every day.

### 3.7 Model registry: when a model is replaced

Each metric has its own model in the Hopsworks Model Registry (`aw_<metric>_24h`).

- Every day, the best Ridge/RF model per metric is compared with the model **in use**, both scored
  on the **same, newest** validation window.
- It replaces the model in use only if it is **at least 0.5% better** (RMSE). This ignores noise
  and stops the model from changing every day for no real gain.
- The model in use is the **newest version**. The registry's "best version" cannot be used: each
  version's stored score comes from a different validation window, so those scores cannot be
  compared with each other (issue 21 in section 4).

Models in use on 30 Dec 2026:

| Metric | Model in use | Version | Since |
|---|---|---|---|
| AQI | Ridge | 1 | 27 Nov |
| Temperature | Random Forest | 2 | 30 Nov |
| Rain amount | Ridge | 3 | 30 Dec |
| Rain yes/no | Random Forest | 2 | 30 Nov |
| Humidity | Random Forest | 13 | 22 Dec |
| UV index | Random Forest | 6 | 20 Dec |
| Wind speed | Ridge | 8 | 10 Dec |
| Wind direction (sin / cos) | Ridge / Random Forest | 1 / 1 | 27 Nov |

**What the history shows.** Between 28 Nov and 11 Dec, models were replaced **23 times**; humidity
alone got 10 new versions. The cause was the bug above: each new model was compared with the version
that had the best *stored* score (from an old window), which looked worse when re-scored on the new
window, so almost any new model "won". From the fix on 12 Dec to 30 Dec (19 days), there were only **5 replacements** (rain amount twice,
humidity twice, UV once), each one at least 0.5% better on the same window. The AQI model trained on 27 Nov is still in use: no new AQI model has been 0.5% better since
(30 Dec: 16.93 new vs 16.95 in use, 0.1% better).

### 3.8 What drives the forecasts (SHAP)

SHAP values are computed after every training run for the model in use (exact contributions for
Ridge, `TreeExplainer` for Random Forest, on 200 sample hours). They are shown on the dashboard
(**Models & explanations** tab) and saved to the feature group `model_explanations`. Grouped by
measurement (all lags and rolling features of a measurement added together):

| Metric (model) | Top drivers (share of total SHAP) |
|---|---|
| AQI (Ridge) | AQI 28%, PM2.5 23%, temperature 9% |
| Temperature (RF) | temperature 77%, UV 11%, time of day/year 5% |
| Humidity (RF) | humidity 55%, UV 15%, temperature 8% |
| UV index (RF) | UV 69%, time of day/year 19%, temperature 4% |
| Rain amount (Ridge) | temperature 16%, UV 15%, time of day/year 12% |
| Rain yes/no (RF) | rain 16%, temperature 16%, time of day/year 14% |
| Wind speed (Ridge) | temperature 16%, PM2.5 14%, time of day/year 14% |

What this shows:

- **AQI** depends mostly on its own recent values and on **PM2.5** (the single strongest feature is
  PM2.5 24 hours earlier). Temperature and UV come next: cold, still, sunless days trap pollution
  (winter inversions).
- **Temperature, humidity and UV** depend mostly on **their own value** at the same hour and on the
  time of day and year, which is why naive is already good for them.
- **Rain and wind** have no single strong driver. Their importance is spread over many weak signals,
  which matches their R² close to 0.

### 3.9 Limitations

- History comes from Open-Meteo, a weather and air-quality **model**, not a ground station. The
  forecasts are therefore forecasts of Open-Meteo's values for Islamabad. AQICN station data is only
  available live (see 1.5).
- The validation window (Sep-Dec) mixes two seasons. The winter test covers the worst air-quality
  season separately.
- Rain is rare in the validation period, so the rain scores rest on few wet hours.

---

## 4. Issues and fixes

Every problem was logged when it happened, with the evidence and the fix. The full log has
**28 entries**: [`docs/issues_and_fixes.md`](issues_and_fixes.md). This section groups them by cause
and gives the main lessons. Numbers in brackets (#) point to the log.

### 4.1 Overview

| Group | Issues | Main lesson |
|---|---|---|
| Scheduling | #4, #12, #19 | GitHub's hourly schedule is not reliable enough for hourly data |
| Hopsworks cost and speed | #7, #10, #14, #16, #26, #28 | on the free tier, every write and every background job has a real cost |
| Hopsworks outages | #3, #9, #15, #20, #25 | the platform sometimes fails for minutes or hours; every call needs a retry, and no outage may lose data |
| Data sources | #5, #6, #8, #11, #17 | sources disagree, and history is not available for all of them |
| Modelling and registry | #13, #18, #21 | comparing scores is only fair on the same window |
| LLM and agents | #23, #24, #25 | the fallback must work, and the system must notice when the LLM is back |
| Packaging and set-up | #1, #2, #22, #27 | each job installs only what it needs, so an import in the wrong place breaks it |

### 4.2 Scheduling: runs that never started (#4, #12, #19)

**Problem.** From 15 to 25 Nov, GitHub's own hourly schedule started only 2 to 4 runs a day
instead of 24 (about 22 runs in 157 hours). Later, GitHub started the nightly maintenance 5 hours
late, and it pushed out an hourly run.

**Fix.** A free outside timer (cron-job.org) now starts the hourly run through the GitHub API, with
a token that can only start workflows in this repository. GitHub's own schedule stays on as a backup.
Maintenance is started by the feature pipeline right after the 02:00 PKT run, in a quiet gap.

**Result.** 236 of the 268 missing live hours fall in 15-26 Nov. Since 4 Dec, 99.7% of live hours
arrived (section 1.4). All missing hours were refilled by the daily backfill, so no hour is missing
from the table.

### 4.3 Hopsworks cost and speed (#7, #10, #14, #16, #26, #28)

**Problem 1: the free budget ran out (#14).** The free tier gives $10 of compute a month. It was used
up in November and almost half of it again in the first 2 days of December. The cause was not our
code: after **every insert**, Hopsworks started an automatic statistics job (PySpark, 3-5 minutes),
about 48 times a day.

**Fix.** Automatic statistics are turned off on every feature group (`no_statistics()` in every
writer). Our own EDA report, which runs on GitHub for free, covers the statistics we need.
**Result:** spending stopped growing and stayed at **$4.81** at every check in the following weeks.

**Problem 2: writes got slower every day (#7, #10, #16, #26).** Saving **one** hourly row went from
2 minutes to 15-24 minutes. The tables are stored in Delta format, and the writer used by the free
tier (delta-rs) writes no checkpoints, so opening a table replays its whole history of changes.
Later, the Agents run (3-4 writes per run) went from 11 to 22 minutes, and 3 runs hit their time limit.

**Fix.** A nightly **table maintenance** job (compact, checkpoint, clean the log, vacuum) runs with
delta-rs on the GitHub runner, so it uses no Hopsworks compute. The Agents run now makes **one**
Forecast Ledger write per run (forecasts and shared state together), and the alerts table is written
only when the alerts change. Every write logs how long it took.
**Result:** the Agents run takes about **10 minutes** again (median, 29-31 Dec), and hourly ingestion
about 14 minutes. One ingestion run still took 28 minutes on 30 Dec, so its limit was raised to 45
minutes (#28).

### 4.4 Hopsworks outages (#3, #9, #15, #20, #25)

**Problem.** Hopsworks sometimes answered with errors that had nothing to do with our code: storage
time-outs on write, HTTP 503 at login, query-service errors on read. On 3 Dec, 8 hourly runs failed
in a row during a storage outage. On 17 Dec, an unreadable Forecast Ledger made the Alert Agent crash.

**Fix.** Every login (5 tries), write (4 tries) and read (4 tries) retries with a growing wait.
An unreadable table now gives an empty result instead of a crash, and the Alert Agent always checks
the forecast made in the same run. The daily backfill refills any hour lost in an outage.
**Result:** the last 30 runs of ingestion, the feature pipeline, the agents and training all
succeeded (checked 1 Jan 2027).

### 4.5 Data sources (#5, #6, #8, #11, #17)

**Problem 1: history (#5, #6, #8).** AQICN has no history and OpenWeather's weather history is not
free, so almost all training data had to come from Open-Meteo. Long Open-Meteo requests timed out.

**Fix.** Open-Meteo history from 1 Jan 2023, fetched in 30-day chunks with retries; OpenWeather's
free **pollution** history for the same period.

**Problem 2: the sources disagree on air quality (#11).** The first fused table took AQI from
Open-Meteo in the history but from AQICN live. The EDA showed the two differ a lot, so the live
forecasts would have started from values on a different scale than the training data.

**Fix.** AQI, PM2.5 and PM10 come from Open-Meteo only, for history and live (section 2.1).

**Problem 3: partial failures were thrown away (#17).** When Open-Meteo's air-quality service
failed, the good weather part of the same call was thrown away, and the logs only said `HTTPError`.

**Fix.** Weather and air quality are used separately; logs show the HTTP status and reason (never the
keys); the backfill also fills empty values in hours that exist.

### 4.6 Modelling and the registry (#13, #18, #21)

**Problem 1: SARIMAX ran out of memory (#18).** On the full hourly series, the Kalman filter kept
a matrix for every hour and needed more than 7 GB.

**Fix.** The filter keeps only what the forecast needs and starts 30 days before validation. The fast
24-hour forecast from every hour is checked against statsmodels' own forecast in the tests. A full run
now takes about 1 minute.

**Problem 2: unfair comparisons in the registry (#13, #21).** Each model version's stored score
comes from a different validation window, so those scores cannot be compared. Picking the "best"
stored score as the model in use meant almost any new model "won" (23 replacements in 2 weeks,
section 3.7).

**Fix.** The new model and the model in use are both scored on the **same, newest** window; the new
one must be at least 0.5% better; the model in use is the newest version.
**Result:** 5 replacements in the 19 days after the fix, each one a real improvement.

### 4.7 LLM and agents (#23, #24, #25)

**Problem 1 (#23).** On the first Alert Agent run, both Gemini calls failed: the pasted API key
ended with a newline. The error text also showed the first characters of the key.

**Fix.** The key is trimmed before use, and any part of the key is removed from error messages
before they are logged (test added). The template fallback wrote the alerts, as designed.

**Problem 2 (#24).** After the key was fixed, the Alert Agent kept reusing the template text from
the failed run, so the LLM was never called again.

**Fix.** Each alert row records who wrote the text (`llm` or `template`) and whether it was reused.
Only LLM text is reused, so after a fallback the LLM is tried again in the next run.

### 4.8 Packaging and set-up (#1, #2, #22, #27)

**Problem.** Each workflow installs only the packages it needs, to stay fast. Three times, an import
in the wrong place broke a job that did not have that package: the tests (#1), the nightly maintenance
(it imported joblib through the Forecast Agent, 3 failed nights, #22), and the first dashboard deploy
(it imported the training code, #27).

**Fix.** Heavy packages are imported only where they are used. Two tests import the maintenance job
and the dashboard with the machine-learning packages **blocked**, so this cannot come back unnoticed.

### 4.9 What we learned

1. **Free services fail in ways you cannot control** (schedules, outages, budgets), so the system
   was built to **record** failures, **retry** and **refill**, not to assume success.
2. **Measure before optimising.** Each slowdown was fixed only after logging the time of each step
   (#16, #26); the cause was never where it first looked.
3. **One consistent source beats more sources** when they disagree (#11).
4. **A fair comparison needs the same data** for both sides, in model evaluation and in the registry
   (#21).
5. **A fallback must be tested in real use.** The template fallback worked from the first day, but it
   took a real failure to find that the system did not go back to the LLM (#24).

---

## 5. Agent performance

Period: the Forecast Agent since **12 Dec 2026**, the Alert Agent since **16 Dec**, the Weather
Report Agent since **19 Dec**, the Drift Agent since **21 Dec**, up to **1 Jan 2027**. All numbers
come from the logs in the feature store (Forecast Ledger, alerts, weather reports, agent call log,
failure log, drift log) and can be re-computed with the **Report numbers** workflow.

### 5.1 How the agents ran

The four agents are nodes in one LangGraph graph, run every hour after the feature pipeline:
`load_state → forecast → alert → [report] → [drift] → save_state`. The report and drift nodes only
run when they are due. The shared state (last alerts, last report, last drift check, last retrain)
is saved in the Forecast Ledger at the end of each run and loaded at the start of the next one.
If one node fails, the error is recorded in the state and the graph goes on.

| | |
|---|---|
| Agents workflow runs (12 Dec - 1 Jan) | 568: **559 succeeded** (98.4%), 2 failed, 3 cancelled, 4 skipped |
| Forecast Agent runs | 490, each with forecasts for all 10 model outputs (4,900 forecasts) |
| Runs forecasting from old features (stale) | 0 |
| Alert records written | 354 (12 of them new or upgraded alerts) |
| Weather reports | 21 |
| Drift checks | 13 (one a day) |

The 2 failures and 3 cancelled runs are the Hopsworks problems in section 4 (#25 and #26).

### 5.2 Forecast Agent: live accuracy

Each hourly run saves its 24-hour-ahead forecasts in the Forecast Ledger. Once the target hour has
passed, the forecast can be compared with what was observed, next to the naive forecast for the
**same hours**:

| Metric | Forecasts checked | RMSE | MAE | Bias | Naive RMSE | Better than naive |
|---|---|---|---|---|---|---|
| AQI | 466 | 20.606 | 15.894 | -5.282 | 24.763 | 16.8% |
| Temperature (°C) | 466 | 1.736 | 1.395 | -0.125 | 1.978 | 12.2% |
| Rain amount (mm/h) | 466 | 0.36 | 0.16 | +0.024 | 0.481 | 25.2% |
| Chance of rain (Brier) | 466 | 0.272 | 0.146 | +0.004 | 0.321 | 15.2% |
| Humidity (%) | 466 | 14.47 | 10.162 | -1.216 | 17.557 | 17.6% |
| UV index | 466 | 0.277 | 0.109 | +0.071 | 0.294 | 5.9% |
| Wind speed (m/s) | 466 | 0.841 | 0.698 | -0.042 | 1.049 | 19.9% |
| Wind direction (sin) | 466 | 0.582 | 0.454 | -0.103 | 0.738 | 21.1% |
| Wind direction (cos) | 466 | 0.593 | 0.454 | +0.174 | 0.713 | 16.9% |

**What this shows.** Live, the models beat naive on every metric, by 6% (UV) to 25% (rain amount),
which is in line with the validation results in section 3. The errors are larger than in
validation for most metrics, because late December is colder, more humid and more polluted than
most of the validation window. The AQI forecasts are on average **5 points too low** (bias −5.3):
the model in use was trained on 27 Nov and has not been replaced since (section 3.7). That low
bias matters for the alerts (5.3).

### 5.3 Alert Agent: alert quality

**Method.** For each hourly run, the Alert Agent's fixed rules were applied twice: once to the
24 hours of forecasts that the agent saw, and once to what was then **observed** in those same 24
hours. If both find a hazard, it is a hit; if only the forecast does, a false alarm; if only the
observation does, a miss. 398 runs had all 24 hours observed.

| Hazard | Runs with a real hazard | Alert raised and hazard happened | False alarms | Missed | Precision | Recall |
|---|---|---|---|---|---|---|
| Air quality (AQI ≥ 101) | 398 | 398 | 0 | 0 | 100% | 100% |
| Rain likely (chance ≥ 70%) | 62 | 0 | 0 | 62 | - | 0% |
| Moderate or heavy rain (≥ 2.5 mm/h) | 24 | 0 | 0 | 24 | - | 0% |
| Cold (≤ 4 °C) | 23 | 0 | 0 | 23 | - | 0% |
| Very dry air (< 20%) | 13 | 0 | 0 | 13 | - | 0% |

**AQI: every unhealthy day was alerted, with no false alarms.** This is easy in Islamabad's winter,
when AQI is above 100 almost all the time. The harder question is the **level**:

| Alert level forecast → level that happened | Runs |
|---|---|
| advisory → advisory | 88 |
| warning → warning | 186 |
| advisory → warning (too low) | 86 |
| warning → advisory (too high) | 38 |

The level was right in **274 of 398 runs
(69%)**. When it was wrong, it
was more often **too low** (86 runs) than too high
(38), which matches the forecasts' low bias. For air quality, a
warning that comes too low is the worse mistake, because sensitive groups get the milder advice.

**Rain, cold and dry air: the hazards were missed.** These did happen (rain in
62 of the checked
windows, cold nights in 23),
but no alert was raised for them. The reason is the models, not the rules: Ridge and Random Forest
forecast close to the **average** outcome, so the forecast rarely reaches a rare extreme. The
chance of rain never reached the 70% rule, and the coldest forecast hour stayed above 4 °C on
nights that did fall below it.

**Rules that never triggered:** muggy heat, heat, high UV and strong wind. These are summer
hazards (heat, high UV, muggy heat) or rare ones (strong wind), so nothing could be checked for them
in this period.

**What would improve it.** (1) Forecast the chance of each hazard directly (for example a model for
"minimum temperature ≤ 4 °C tomorrow") instead of applying the rule to an average forecast.
(2) Set the rain rule on a calibrated probability (a 40% chance is already a useful warning in a
dry winter). (3) Correct the AQI bias with the newest data, so fewer warnings come too low.

### 5.4 Alert and report texts

The rules decide **whether** there is a hazard and **how severe** it is; the LLM only writes the
words for the three audiences (general public, sensitive groups, outdoor workers). Each answer is
checked before use: valid JSON, one message per hazard and audience, the exact worst value
included. If the LLM fails or the answer fails the check, a built-in template writes the text.

| | |
|---|---|
| Alert runs whose text came from the LLM | **353 of 354** |
| ...from the template fallback | 1 (16 Dec, the API key problem #23) |
| Alert runs that reused the previous text (same hazards) | 336 |
| Weather reports written by the LLM | **21 of 21** |

Reusing the text when the hazards do not change means a new LLM call only when something changes,
which kept the number of calls low (75 in 17 days) and well inside the free quota.

### 5.5 LLM calls and failures

Every call is logged with its prompt, response, latency and status (`agent_call_log`); every
failed call is also written to `agent_failure_log`.

| | |
|---|---|
| LLM calls (16 Dec - 1 Jan) | 75 |
| Answered | 38 |
| **Failed** | **37 (49%)**, all 37 in the failure log |
| Time to answer (answered calls) | median 2.7 s, 95th percentile 33 s |

Failed calls by model and reason:

| Model | Calls | Answered | Failed |
|---|---|---|---|
| `gemini-flash-latest` | 40 | 6 | 34 |
| `gemini-3.5-flash-lite` | 32 | 31 | 1 |
| `gemini-3.1-flash-lite` | 1 | 1 | 0 |
| `gemini-2.5-flash` | 2 | 0 | 2 |

| Reason | Calls |
|---|---|
| No answer within 40 s (time-out) | 25 |
| HTTP 503 "busy", still busy after one retry | 9 |
| Other request errors | 2 |
| HTTP 404 (model retired by the provider) | 1 |

**What this shows.** Almost half of the calls failed, but the users almost never saw it: each
failure was followed by the next model in the list, and 353 of 354 alert texts and all 21 reports
were still written by the LLM. Nearly all failures came from **one model**
(`gemini-flash-latest`: 34 of 40 calls failed), while `gemini-3.5-flash-lite` answered 31 of 32.
On 1 Jan the model order was changed to follow this log (#30), so the reliable model is tried first.
The fallback chain did its job; the log made it possible to see that the first link was the weak one.

### 5.6 Drift Agent: drift detection

**What was detected.** The Drift Agent ran its check every day from 21 Dec (13 checks):

| Drift type | Input or metric | Days with drift |
|---|---|---|
| Data | AQI | 13 |
| Data | Humidity | 13 |
| Data | Wind speed | 12 |
| Data | Temperature | 9 |
| Data | PM10 / PM2.5 / UV | 6 / 3 / 5 |
| Model | Wind direction (cos) | 6 |
| Model | Humidity | 4 |
| Model | AQI | 3 |
| Model | Chance of rain | 1 |

**Actions.** Every check with drift alerted the team: the agent opened GitHub issue #1
"Drift detected" on 21 Dec and added a comment with the scores on each of the next 12 days with
drift. It asked for an extra training run **8 times** (at most once in 24 hours). All 8 runs
succeeded, and **2 of them produced a better model**, which replaced the one in use: humidity on
22 Dec and rain amount on 30 Dec. In the other 6, no new model was 0.5% better, so the model in use
stayed. So retraining on drift worked as designed: it gave a new model a chance, and the registry
rule only let it in when it was really better.

**Data drift: most alarms were false alarms.** AQI and humidity showed data drift on every single
day. But the live AQI was not unusual: the mean of the last 7 days was 141.68,
against 141.44 in the same weeks of earlier years. To test the check itself,
it was run on all 104 weeks of the two years before, where nothing was wrong:

| Input | Median PSI in a normal week | Normal weeks over 0.25 | Learned threshold (99th percentile) |
|---|---|---|---|
| AQI | 1.915 | 99% | 6.785 |
| PM2.5 | 0.372 | 66% | 3.221 |
| PM10 | 0.864 | 81% | 3.543 |
| Temperature | 0.801 | 79% | 2.925 |
| Rain | 0.0 | 7% | 0.786 |
| Humidity | 0.698 | 72% | 4.899 |
| UV index | 0.018 | 0% | 0.25 |
| Wind speed | 0.226 | 46% | 1.543 |

With the usual PSI threshold of 0.25, the check would have fired in **99% of normal weeks for AQI**
and 66-81% for PM, temperature and humidity. The 0.25 rule of thumb was made for large samples of
independent records (it comes from credit scoring). One week of hourly weather is neither: hours
follow each other, and a single week covers a much narrower range than six weeks from three earlier
years, so the score is high even when nothing has changed. Open-Meteo's US AQI is also based on
24-hour averages of PM, which makes it even smoother from hour to hour.

**Fix (#29).** Each input now has its own threshold, learned from the history: the level that 99%
of normal weeks stay under, never below 0.25. The check now fires only for a week that is more
unusual than anything in the last two years. The trade-off: a real but **small** change in the
inputs is no longer reported. That is acceptable here because **model drift**, which measures the
forecast error directly, is still checked every day with its own threshold (1.5 × the usual error),
and that is the signal that matters for the forecasts.

**Model drift: occasional.** The forecast error was more than 1.5 times the validation error on
a few days for wind direction (6 days), humidity (4), AQI (3) and the chance of rain (1). Most of
these were short spells, for example a humid, rainy week. On 1 Jan, wind direction (1.55) and the
chance of rain (1.68) were just above 1.5 again, so retraining was requested that day. After the
request on 22 Dec, a better humidity model was found and put in use.

### 5.7 Summary

| Agent | Works as designed? | Main finding |
|---|---|---|
| Forecast | yes | beats naive live on every metric (6-25%); AQI forecasts 5 points too low on average |
| Alert | yes | every unhealthy-air day alerted with no false alarms; level right 69%; rare hazards (rain, cold) missed because the models forecast averages |
| Weather Report | yes | 21 of 21 reports written by the LLM |
| Drift | yes, after a fix | the alarm and retraining chain worked end to end (issue, 8 retrains, 2 better models), but the fixed 0.25 data-drift threshold gave false alarms; now learned from history |
| LLM calls | yes | 49% of calls failed, but the fallback chain kept LLM text at 99.7% of alerts; model order now follows the log |
