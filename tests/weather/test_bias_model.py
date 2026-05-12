import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from src.weather.bias_model import BiasModel

MODEL_DIR = Path("/tmp/test_weather_models")


@pytest.fixture
def training_df():
    """Synthetic training data: NWS underforecasts NYC summer highs by ~3°F."""
    rng = np.random.default_rng(42)
    n = 200
    months = rng.integers(1, 13, n)
    nws_high = 60 + 20 * np.sin((months - 3) * np.pi / 6) + rng.normal(0, 5, n)
    actual_high = nws_high + 3.0 + rng.normal(0, 2, n)  # systematic +3 bias
    nws_low = nws_high - 15 + rng.normal(0, 3, n)
    actual_low = nws_low + 1.5 + rng.normal(0, 2, n)
    return pd.DataFrame({
        "city": ["New York"] * n,
        "month": months,
        "day_of_week": rng.integers(0, 7, n),
        "horizon_hours": [24] * n,
        "forecast_high": nws_high,
        "forecast_low": nws_low,
        "nbm_spread": nws_high - nws_low,
        "actual_high": actual_high,
        "actual_low": actual_low,
        "error_high": actual_high - nws_high,
        "error_low": actual_low - nws_low,
    })


def test_train_reduces_rmse_vs_naive(training_df):
    model = BiasModel(model_dir=MODEL_DIR)
    metrics = model.train(training_df)
    # Model RMSE should be lower than naive (just using NWS forecast directly)
    naive_rmse_high = float(np.std(training_df["error_high"]))
    assert metrics["high_rmse"] < naive_rmse_high, "bias model should outperform naive baseline"


def test_predict_returns_four_values(training_df):
    model = BiasModel(model_dir=MODEL_DIR)
    model.train(training_df)
    corrected_high, corrected_low, high_rmse, low_rmse = model.predict(
        city="New York", month=7, day_of_week=2,
        horizon_hours=24, nws_high=85.0, nws_low=68.0, nbm_spread=17.0
    )
    assert corrected_high > 0
    assert corrected_low > 0
    assert high_rmse > 0
    assert low_rmse > 0


def test_predict_corrects_in_right_direction(training_df):
    model = BiasModel(model_dir=MODEL_DIR)
    model.train(training_df)
    corrected_high, _, _, _ = model.predict(
        city="New York", month=7, day_of_week=2,
        horizon_hours=24, nws_high=85.0, nws_low=68.0, nbm_spread=17.0
    )
    # Training data has systematic +3 bias → corrected should be > nws
    assert corrected_high > 85.0


def test_save_and_load(training_df):
    model = BiasModel(model_dir=MODEL_DIR)
    model.train(training_df)
    model.save()
    model2 = BiasModel(model_dir=MODEL_DIR)
    model2.load()
    c1, _, _, _ = model.predict("New York", 7, 2, 24, 85.0, 68.0, 17.0)
    c2, _, _, _ = model2.predict("New York", 7, 2, 24, 85.0, 68.0, 17.0)
    assert c1 == pytest.approx(c2)
