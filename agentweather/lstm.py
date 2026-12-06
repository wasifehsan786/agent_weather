"""Deep-learning model family: one LSTM that forecasts every metric 24 h ahead at once.

Input  : the last SEQ_H hours of the base measurements plus time-of-day and season,
         scaled with means and standard deviations from the TRAINING rows only.
Output : the 8 continuous targets (scaled) and the rain yes/no probability.
Loss   : mean squared error on the 8 scaled targets + binary cross-entropy for rain.

Fair evaluation, same as the other families:
  * trained on training rows only; the last VAL_FRAC of them (in time order) decide early
    stopping, so the real validation period is never used for any choice;
  * predictions are made for exactly the validation rows the other models are scored on;
  * a sequence ending at hour t uses data up to t only (checked in the tests).
"""
import logging
import time

import numpy as np
import pandas as pd

log = logging.getLogger("agentweather.lstm")

SEQ_H = 48
INPUTS = ["aqi", "pm2_5", "pm10", "temp_c", "precip_mm", "humidity_pct", "uv_index",
          "wind_speed_ms", "wind_sin", "wind_cos", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
REG_METRICS = ["aqi", "temp_c", "precip_mm", "humidity_pct", "uv_index",
               "wind_speed_ms", "wind_sin", "wind_cos"]
HIDDEN = 64
EPOCHS = 30
PATIENCE = 4
BATCH = 256
LR = 2e-3
VAL_FRAC = 0.1
SEED = 42


def _target(metric):
    return "target_rain_24h" if metric == "rain" else f"target_{metric}_24h"


def _grid(full: pd.DataFrame) -> pd.DataFrame:
    """The feature table on a complete hourly grid, so row i-1 is always one hour before i."""
    g = full.drop_duplicates("ts", keep="last").set_index("ts").sort_index()
    return g.asfreq("h")


def _windows(x: np.ndarray, end_pos: np.ndarray, seq: int) -> np.ndarray:
    """Stack x[end-seq+1 : end+1] for each end position -> (n, seq, features)."""
    idx = end_pos[:, None] + np.arange(-seq + 1, 1)[None, :]
    return x[idx]


class _Scaler:
    def fit(self, a: np.ndarray):
        self.mean = np.nanmean(a, axis=0)
        self.std = np.nanstd(a, axis=0)
        self.std[~np.isfinite(self.std) | (self.std == 0)] = 1.0
        return self

    def __call__(self, a):
        return (a - self.mean) / self.std

    def inverse(self, a):
        return a * self.std + self.mean


def _net(n_in: int, n_out: int):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_in, HIDDEN, batch_first=True)
            self.drop = nn.Dropout(0.1)
            self.head = nn.Linear(HIDDEN, n_out)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1, :]))

    return Net()


def _samples(grid: pd.DataFrame, ts: pd.Series, x_all: np.ndarray, need_target: bool):
    """Window positions for the given hours; keep only windows without missing values."""
    pos = grid.index.get_indexer(pd.DatetimeIndex(ts))
    ok = pos >= SEQ_H - 1
    pos = np.where(ok, pos, SEQ_H - 1)
    X = _windows(x_all, pos, SEQ_H)
    ok &= ~np.isnan(X).any(axis=(1, 2))
    if need_target:
        Y = grid[[_target(m) for m in REG_METRICS + ["rain"]]].to_numpy("float64")[pos]
        ok &= ~np.isnan(Y).any(axis=1)
        return X, Y, ok
    return X, None, ok


def train_and_predict(train: pd.DataFrame, val: pd.DataFrame, full: pd.DataFrame,
                      epochs: int = EPOCHS) -> dict:
    """Train on train rows, return {metric: predictions for val rows (NaN where impossible)}."""
    import torch

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    grid = _grid(full)
    raw_x = grid[INPUTS].to_numpy("float64")
    train_pos = grid.index.get_indexer(pd.DatetimeIndex(train["ts"]))
    x_scale = _Scaler().fit(raw_x[train_pos])           # training rows only
    x_all = x_scale(raw_x)

    X, Y, ok = _samples(grid, train["ts"], x_all, need_target=True)
    X, Y = X[ok], Y[ok]
    y_scale = _Scaler().fit(Y[:, :-1])
    Yr = y_scale(Y[:, :-1])
    Yc = Y[:, -1:]

    cut = int(len(X) * (1 - VAL_FRAC))                   # time-ordered: last part = stop check
    to_t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    Xtr, Xes = to_t(X[:cut]), to_t(X[cut:])
    Ytr, Yes = to_t(np.hstack([Yr[:cut], Yc[:cut]])), to_t(np.hstack([Yr[cut:], Yc[cut:]]))

    net = _net(len(INPUTS), len(REG_METRICS) + 1)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    mse, bce = torch.nn.MSELoss(), torch.nn.BCEWithLogitsLoss()
    n_reg = len(REG_METRICS)

    def loss_fn(out, y):
        return mse(out[:, :n_reg], y[:, :n_reg]) + bce(out[:, n_reg], y[:, n_reg])

    best, best_state, bad = np.inf, None, 0
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        net.train()
        order = torch.randperm(len(Xtr))
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(net(Xtr[b]), Ytr[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            es_loss = float(loss_fn(net(Xes), Yes))
        log.info("lstm epoch %2d  early-stop loss %.4f  (%.0f s)", epoch, es_loss,
                 time.monotonic() - start)
        if es_loss < best - 1e-4:
            best, bad = es_loss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()

    Xv, _, okv = _samples(grid, val["ts"], x_all, need_target=False)
    with torch.no_grad():
        out = net(to_t(np.nan_to_num(Xv))).numpy()
    reg = y_scale.inverse(out[:, :n_reg])
    rain = 1 / (1 + np.exp(-out[:, n_reg]))
    preds = {m: np.where(okv, reg[:, i], np.nan) for i, m in enumerate(REG_METRICS)}
    preds["rain"] = np.where(okv, rain, np.nan)
    log.info("lstm trained on %d windows (%d for early stopping), best loss %.4f, "
             "covers %.1f%% of validation rows", cut, len(X) - cut, best, 100 * okv.mean())
    return preds
