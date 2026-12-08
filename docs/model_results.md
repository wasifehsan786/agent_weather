# Model results

All errors are RMSE on the original scale (lower is better). "Naive" = the value 24 h
before the target time. Every model is trained only on data before its test window, with a
24-hour gap, and every model is scored on exactly the same hours.

## Main test: last 120 days (6 Aug to 4 Dec 2026)

Training run of 6 Dec 2026. This window decides which model is registered.

| Metric | Naive | Ridge | Random Forest | SARIMAX | LSTM | Best |
|---|---|---|---|---|---|---|
| AQI | 18.6 | **16.3** | 16.8 | 18.2 | 17.1 | Ridge |
| Temperature (°C) | 1.52 | 1.38 | **1.37** | 1.80 | 1.83 | Random Forest |
| Humidity (%) | 9.60 | **8.22** | 8.30 | 8.94 | 8.83 | Ridge |
| UV index | 0.41 | 0.38 | **0.36** | 0.45 | 0.45 | Random Forest |
| Wind speed (m/s) | 1.00 | **0.78** | 0.78 | 0.78 | 0.78 | about equal |
| Precipitation (mm) | 0.77 | 0.56 | **0.55** | 0.57 | **0.55** | RF = LSTM |
| Rain yes/no (probability) | 0.41 | 0.31 | **0.30** | - | 0.31 | Random Forest |

Findings:
- SARIMAX and the LSTM never clearly win, and both are worse than naive for temperature
  and UV, which have a strong daily rhythm that "same hour yesterday" already captures.
- The LSTM stopped improving after 2 epochs: its early-stopping period (spring and summer
  2026) differs from the test period (autumn), so it struggles with the change of season.
  Ridge and Random Forest use month, lag and rolling features and adapt better.
- Rain amount and wind speed have R² close to 0 for every model: the models mostly
  predict the usual value and miss sudden changes. The rain yes/no probability is the
  more useful rain forecast.

## Winter test: 1 Nov 2025 to 28 Feb 2026 (AQI season)

Training data up to 30 Oct 2025; data after the window not used. Run of 8 Dec 2026.
In this window the mean AQI was 133 and 40% of hours were above 150 (unhealthy).

| Model | AQI RMSE | AQI MAE | AQI R² |
|---|---|---|---|
| Naive | 14.6 | **10.3** | 0.68 |
| Ridge | 13.5 | 10.6 | 0.73 |
| Random Forest | 14.2 | 11.3 | 0.70 |
| SARIMAX | 14.6 | 10.7 | 0.68 |
| LSTM | **13.3** | 10.5 | **0.73** |

Best per metric in winter: AQI LSTM, temperature RF, precipitation SARIMAX, humidity
Ridge, UV Ridge, wind speed RF, rain yes/no RF.

Findings:
- In winter, AQI stays high for days at a time, so "same as yesterday" is already a strong
  forecast (R² 0.68). The models gain only 2-9% RMSE over naive, and naive even has the
  lowest MAE: the models reduce the big misses but not the typical error.
- No single family wins every season: Ridge is best for AQI in autumn, the LSTM in winter.
  This supports retraining daily and replacing a model only when it is clearly better.
