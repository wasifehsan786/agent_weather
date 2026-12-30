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
3. Model choices and results (to be written)
4. Issues and fixes (to be written)
5. Agent performance (to be written)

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
