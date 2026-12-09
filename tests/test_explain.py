import numpy as np
import pandas as pd
import pytest

pytest.importorskip("shap")

from agentweather import explain, features, train  # noqa: E402
from tests.test_features import make_raw  # noqa: E402


@pytest.fixture(scope="module")
def trained():
    feats = features.build_features(make_raw(hours=24 * 60))
    return train.train_all(feats, val_days=10, with_sarimax=False, with_lstm=False)


def test_linear_shap_adds_up_to_the_prediction(trained):
    results, models, val, cols = trained
    model = models[("temp_c", "ridge")]
    X = val[cols].head(50)
    sv = explain.shap_values(model, X, "temp_c")
    pred = model.predict(X)
    # contributions + the mean prediction over the sample = each prediction
    assert np.allclose(sv.sum(axis=1) + pred.mean(), pred, atol=1e-6)


def test_tree_shap_adds_up_to_the_prediction(trained):
    results, models, val, cols = trained
    model = models[("temp_c", "random_forest")]
    X = val[cols].head(30)
    import shap
    ex = shap.TreeExplainer(model)
    sv = explain.shap_values(model, X, "temp_c")
    assert np.allclose(sv.sum(axis=1) + ex.expected_value, model.predict(X), atol=1e-3)


def test_explain_table_covers_every_chosen_metric(trained):
    results, models, val, cols = trained
    chosen = train.best_per_metric(results)
    in_use = {m: (f, models[(m, f)], cols) for m, f in chosen.items()}
    table = explain.explain(in_use, val, sample=60)
    assert set(table["metric"]) == set(chosen)
    assert (table["mean_abs_shap"] >= 0).all()
    first = table[table["rank"] == 1]
    assert len(first) == len(chosen)
    groups = explain.by_group(table)
    assert np.allclose(groups.groupby("metric")["share"].sum(), 1.0)


def test_feature_groups():
    assert explain.feature_group_of("aqi_lag24h") == "aqi"
    assert explain.feature_group_of("temp_c_mean6h") == "temp_c"
    assert explain.feature_group_of("wind_speed_ms_diff3h") == "wind_speed_ms"
    assert explain.feature_group_of("hour_cos") == "time of day/year"
    assert explain.feature_group_of("pm2_5") == "pm2_5"
