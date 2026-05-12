import json
import pytest
from pathlib import Path
from datetime import date
from unittest.mock import AsyncMock, patch, MagicMock

from src.weather.noaa_client import NOAAClient, Forecast
from src.weather.city_registry import get_city

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def nws_response():
    return json.loads((FIXTURE_DIR / "nws_forecast.json").read_text())


@pytest.fixture
def nyc():
    return get_city("New York")


@pytest.mark.asyncio
async def test_parse_forecast_daytime_high(nws_response, nyc):
    client = NOAAClient(db_path=":memory:")
    forecast = client._parse_forecast(nws_response["properties"]["periods"], date(2026, 5, 12), nyc.name)
    assert forecast.forecast_high == 88.0
    assert forecast.city == "New York"
    assert forecast.target_date == date(2026, 5, 12)


@pytest.mark.asyncio
async def test_parse_forecast_overnight_low(nws_response, nyc):
    client = NOAAClient(db_path=":memory:")
    forecast = client._parse_forecast(nws_response["properties"]["periods"], date(2026, 5, 12), nyc.name)
    assert forecast.forecast_low == 65.0


@pytest.mark.asyncio
async def test_parse_forecast_next_day(nws_response, nyc):
    client = NOAAClient(db_path=":memory:")
    forecast = client._parse_forecast(nws_response["properties"]["periods"], date(2026, 5, 13), nyc.name)
    assert forecast.forecast_high == 91.0
    assert forecast.forecast_low == 68.0


@pytest.mark.asyncio
async def test_nbm_spread_computed_from_range(nws_response, nyc):
    client = NOAAClient(db_path=":memory:")
    forecast = client._parse_forecast(nws_response["properties"]["periods"], date(2026, 5, 12), nyc.name)
    # nbm_spread = high - low as proxy
    assert forecast.nbm_spread == pytest.approx(88.0 - 65.0)


@pytest.mark.asyncio
async def test_get_forecast_calls_nws_api(nws_response, nyc):
    mock_session = MagicMock()
    mock_resp = AsyncMock()
    mock_resp.json = AsyncMock(return_value=nws_response)
    mock_resp.status = 200
    mock_session.get = MagicMock(return_value=AsyncMock(__aenter__=AsyncMock(return_value=mock_resp), __aexit__=AsyncMock(return_value=False)))

    client = NOAAClient(db_path=":memory:")
    with patch("aiohttp.ClientSession", return_value=MagicMock(__aenter__=AsyncMock(return_value=mock_session), __aexit__=AsyncMock(return_value=False))):
        forecast = await client.get_forecast(nyc, date(2026, 5, 12))

    assert isinstance(forecast, Forecast)
    assert forecast.forecast_high == 88.0
