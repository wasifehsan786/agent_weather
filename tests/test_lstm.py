import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from agentweather import features, lstm, train  # noqa: E402
from tests.test_features import make_raw  # noqa: E402


@pytest.fixture(scope="module")
def split():
    feats = features.build_features(make_raw(hours=24 * 60))
    data = train.usable_rows(feats, train.feature_columns(feats))
    tr, va = train.split_time(data, val_days=10)
    return feats, tr, va


def test_predicts_every_metric_for_every_validation_row(split):
    feats, tr, va = split
    preds = lstm.train_and_predict(tr, va, feats, epochs=3)
    assert set(preds) == set(lstm.REG_METRICS) | {"rain"}
    for p in preds.values():
        assert len(p) == len(va)
        assert np.isfinite(p).mean() > 0.95
    assert ((preds["rain"] >= 0) & (preds["rain"] <= 1)).all()


def test_window_uses_only_the_past(split):
    feats, tr, va = split
    grid = lstm._grid(feats)
    x = grid[lstm.INPUTS].to_numpy("float64")
    pos = np.array([100])
    w1 = lstm._windows(x, pos, lstm.SEQ_H)
    x2 = x.copy()
    x2[101:] += 1000                          # change everything after hour 100
    w2 = lstm._windows(x2, pos, lstm.SEQ_H)
    assert np.array_equal(w1, w2)
    assert np.array_equal(w1[0, -1], x[100])  # the window ends at the forecast hour


def test_scaler_ignores_constant_columns():
    s = lstm._Scaler().fit(np.array([[1.0, 5.0], [3.0, 5.0]]))
    assert np.allclose(s(np.array([[2.0, 5.0]])), [[0.0, 0.0]])
