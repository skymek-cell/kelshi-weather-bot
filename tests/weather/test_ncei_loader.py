import json
import pytest
import pandas as pd
from pathlib import Path
from datetime import date
from unittest.mock import AsyncMock, patch, MagicMock

from src.weather.ncei_loader import NCEILoader
from src.weather.city_registry import get_city

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def loader():
    return NCEILoader(ncei_api_key="test-key")


@pytest.fixture
def nyc():
    return get_city("New York")


def test_parse_ghcn_response(loader):
    raw = json.loads((FIXTURE_DIR / "ncei_ghcn.json").read_text())
    df = loader._parse_ghcn(raw)
    assert len(df) == 2
    assert "actual_high" in df.columns
    assert "actual_low" in df.columns
    assert df.iloc[0]["actual_high"] == 42.0
    assert df.iloc[0]["actual_low"] == 28.0


def test_parse_iem_mos_response(loader):
    raw = json.loads((FIXTURE_DIR / "iem_mos.json").read_text())
    df = loader._parse_iem_mos(raw)
    assert len(df) == 2
    assert "forecast_high" in df.columns
    assert "forecast_low" in df.columns
    assert df.iloc[0]["forecast_high"] == 43.0
    assert df.iloc[0]["forecast_low"] == 27.0


def test_build_training_table_merges_actuals_and_forecasts(loader):
    actuals = pd.DataFrame({
        "date": [date(2022, 1, 1), date(2022, 1, 2)],
        "actual_high": [42.0, 38.0],
        "actual_low": [28.0, 25.0],
    })
    forecasts = pd.DataFrame({
        "date": [date(2022, 1, 1), date(2022, 1, 2)],
        "forecast_high": [43.0, 39.0],
        "forecast_low": [27.0, 24.0],
        "nbm_spread": [16.0, 15.0],
    })
    df = loader._merge_training_table(actuals, forecasts, city="New York")
    assert len(df) == 2
    assert "error_high" in df.columns
    assert df.iloc[0]["error_high"] == pytest.approx(42.0 - 43.0)
    assert df.iloc[0]["month"] == 1
    assert df.iloc[0]["day_of_week"] == date(2022, 1, 1).weekday()
