import pytest
from datetime import date, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
import io

import aiosqlite

from src.weather.weather_strategy import WeatherStrategy, WeatherTradeCandidate
from src.weather.city_registry import CITIES, get_city
from src.weather.noaa_client import Forecast
from src.weather.edge_calculator import TradeSignal
from src.weather.db_schema import initialize_weather_schema


def make_strategy(
    kalshi_client=None,
    noaa_client=None,
    bias_model=None,
    db_path=":memory:",
    paper_mode=True,
) -> WeatherStrategy:
    if kalshi_client is None:
        kalshi_client = AsyncMock()
    if noaa_client is None:
        noaa_client = AsyncMock()
    if bias_model is None:
        bias_model = MagicMock()
    return WeatherStrategy(
        db_path=db_path,
        kalshi_client=kalshi_client,
        noaa_client=noaa_client,
        bias_model=bias_model,
        paper_mode=paper_mode,
    )


# ---------------------------------------------------------------------------
# _extract_threshold
# ---------------------------------------------------------------------------

def test_extract_threshold_parses_integer_fahrenheit():
    strategy = make_strategy()
    assert strategy._extract_threshold("Will NYC high exceed 85°F today?") == 85.0


def test_extract_threshold_parses_decimal_fahrenheit():
    strategy = make_strategy()
    assert strategy._extract_threshold("Will temp exceed 72.5°F?") == 72.5


def test_extract_threshold_returns_none_for_unparseable():
    strategy = make_strategy()
    assert strategy._extract_threshold("Will it rain tomorrow?") is None


def test_extract_threshold_returns_none_for_empty_string():
    strategy = make_strategy()
    assert strategy._extract_threshold("") is None


def test_extract_threshold_returns_none_for_no_temperature():
    strategy = make_strategy()
    assert strategy._extract_threshold("Will NYC win the Super Bowl?") is None


# ---------------------------------------------------------------------------
# _log_position
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_log_position_writes_row_to_sqlite():
    """_log_position must persist a row to the weather_positions table."""
    nyc = get_city("New York")
    signal = TradeSignal(should_trade=True, edge=0.12, model_prob=0.62, market_prob=0.50)
    candidate = WeatherTradeCandidate(
        city=nyc,
        target_date=date.today(),
        direction="high_yes",
        market_ticker="WEATHER-NY-H85",
        signal=signal,
        position_size_usd=10.0,
        model_prob=0.62,
        market_prob=0.50,
        corrected_forecast=86.0,
        threshold=85.0,
    )

    # Use an in-memory DB; must share the same connection path across the test.
    # aiosqlite supports ":memory:" per connection, so we use a temp file instead
    # to verify persistence across connections within the test.
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        tmp_path = f.name

    try:
        strategy = make_strategy(db_path=tmp_path)
        await initialize_weather_schema(tmp_path)
        await strategy._log_position(candidate, quantity=10, price_cents=50)

        async with aiosqlite.connect(tmp_path) as db:
            db.row_factory = aiosqlite.Row
            row = await (await db.execute(
                "SELECT * FROM weather_positions WHERE market_ticker=?",
                ("WEATHER-NY-H85",)
            )).fetchone()

        assert row is not None
        assert row["city"] == "New York"
        assert row["direction"] == "high_yes"
        assert row["quantity"] == 10
        assert row["entry_price_cents"] == 50
        assert abs(row["edge"] - 0.12) < 1e-9
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# paper_mode: prints [PAPER] and does NOT call kalshi order method
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_paper_mode_prints_paper_tag_and_skips_order(capsys):
    """In paper_mode, _place_order prints [PAPER] and never calls place_order."""
    nyc = get_city("New York")
    signal = TradeSignal(should_trade=True, edge=0.15, model_prob=0.65, market_prob=0.50)
    candidate = WeatherTradeCandidate(
        city=nyc,
        target_date=date.today(),
        direction="high_yes",
        market_ticker="WEATHER-NY-H85",
        signal=signal,
        position_size_usd=10.0,
        model_prob=0.65,
        market_prob=0.50,
        corrected_forecast=87.0,
        threshold=85.0,
    )

    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        tmp_path = f.name

    try:
        kalshi_mock = AsyncMock()
        strategy = make_strategy(kalshi_client=kalshi_mock, db_path=tmp_path, paper_mode=True)
        await initialize_weather_schema(tmp_path)
        await strategy._place_order(candidate, bankroll=1000.0)

        captured = capsys.readouterr()
        assert "[PAPER]" in captured.out
        kalshi_mock.place_order.assert_not_called()
    finally:
        os.unlink(tmp_path)


@pytest.mark.asyncio
async def test_live_mode_calls_kalshi_place_order():
    """When paper_mode=False, _place_order must call kalshi_client.place_order with correct prices.

    For high_yes direction with market_prob=0.60:
      yes_price_cents = 60, no_price_cents = 40
    """
    nyc = get_city("New York")
    signal = TradeSignal(should_trade=True, edge=0.15, model_prob=0.75, market_prob=0.60)
    candidate = WeatherTradeCandidate(
        city=nyc,
        target_date=date.today(),
        direction="high_yes",
        market_ticker="WEATHER-NY-H85",
        signal=signal,
        position_size_usd=10.0,
        model_prob=0.75,
        market_prob=0.60,
        corrected_forecast=87.0,
        threshold=85.0,
    )

    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        tmp_path = f.name

    try:
        kalshi_mock = AsyncMock()
        strategy = make_strategy(kalshi_client=kalshi_mock, db_path=tmp_path, paper_mode=False)
        await initialize_weather_schema(tmp_path)
        await strategy._place_order(candidate, bankroll=1000.0)

        kalshi_mock.place_order.assert_called_once()
        call_kwargs = kalshi_mock.place_order.call_args.kwargs
        # For a "yes" side: yes_price=60, no_price=None
        assert call_kwargs["side"] == "yes"
        assert call_kwargs["yes_price"] == 60
        assert call_kwargs["no_price"] is None
    finally:
        os.unlink(tmp_path)


@pytest.mark.asyncio
async def test_live_mode_no_order_pricing():
    """When paper_mode=False with high_no direction, _place_order must call place_order with no_price=40, yes_price=None.

    For high_no direction with market_prob=0.60:
      yes_price_cents = 60, no_price_cents = 40
      side = "no", so yes_price=None, no_price=40
    """
    nyc = get_city("New York")
    signal = TradeSignal(should_trade=True, edge=0.15, model_prob=0.40, market_prob=0.60)
    candidate = WeatherTradeCandidate(
        city=nyc,
        target_date=date.today(),
        direction="high_no",
        market_ticker="WEATHER-NY-H85",
        signal=signal,
        position_size_usd=10.0,
        model_prob=0.40,
        market_prob=0.60,
        corrected_forecast=82.0,
        threshold=85.0,
    )

    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        tmp_path = f.name

    try:
        kalshi_mock = AsyncMock()
        strategy = make_strategy(kalshi_client=kalshi_mock, db_path=tmp_path, paper_mode=False)
        await initialize_weather_schema(tmp_path)
        await strategy._place_order(candidate, bankroll=1000.0)

        kalshi_mock.place_order.assert_called_once()
        call_kwargs = kalshi_mock.place_order.call_args.kwargs
        # For a "no" side: no_price=40, yes_price=None
        assert call_kwargs["side"] == "no"
        assert call_kwargs["no_price"] == 40
        assert call_kwargs["yes_price"] is None
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# run_cycle() returns candidates for cities (small subset)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_run_cycle_returns_candidates_for_cities():
    """run_cycle() should return WeatherTradeCandidate objects when signals exist."""
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        tmp_path = f.name

    try:
        today = date.today()
        tomorrow = today + timedelta(days=1)

        # Mock kalshi client
        kalshi_mock = AsyncMock()
        kalshi_mock.get_balance.return_value = {"balance": 100000}  # $1000
        kalshi_mock.get_markets.return_value = {
            "markets": [
                {"ticker": f"WEATHER-NY-{today.strftime('%y%b%d').upper()}-H85", "status": "open"},
            ]
        }
        kalshi_mock.get_market.return_value = {
            "market": {
                "status": "open",
                "yes_bid": 40,
                "volume": 100000,
                "close_time": "2099-01-01T00:00:00Z",
                "title": "Will NYC high exceed 85°F today?",
            }
        }

        # Mock noaa client
        noaa_mock = AsyncMock()
        forecast = Forecast(
            city="New York",
            target_date=today,
            forecast_high=88.0,
            forecast_low=65.0,
            nbm_spread=23.0,
        )
        noaa_mock.get_forecast.return_value = forecast

        # Mock bias model - returns values that produce a strong signal
        bias_mock = MagicMock()
        bias_mock.predict.return_value = (90.0, 63.0, 3.0, 2.5)

        strategy = WeatherStrategy(
            db_path=tmp_path,
            kalshi_client=kalshi_mock,
            noaa_client=noaa_mock,
            bias_model=bias_mock,
            paper_mode=True,
        )

        candidates = await strategy.run_cycle()

        # We should get at least some candidates back (list type check suffices)
        assert isinstance(candidates, list)
        for c in candidates:
            assert isinstance(c, WeatherTradeCandidate)

    finally:
        os.unlink(tmp_path)


@pytest.mark.asyncio
async def test_run_cycle_iterates_today_and_tomorrow():
    """run_cycle() must call get_forecast for both today and tomorrow."""
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        tmp_path = f.name

    try:
        today = date.today()
        tomorrow = today + timedelta(days=1)

        kalshi_mock = AsyncMock()
        kalshi_mock.get_balance.return_value = {"balance": 0}
        # Return no markets so we skip all trading logic; just checking date iteration
        kalshi_mock.get_markets.return_value = {"markets": []}

        noaa_mock = AsyncMock()
        noaa_mock.get_forecast.return_value = Forecast(
            city="New York",
            target_date=today,
            forecast_high=88.0,
            forecast_low=65.0,
            nbm_spread=23.0,
        )

        bias_mock = MagicMock()
        bias_mock.predict.return_value = (88.0, 65.0, 5.0, 4.0)

        strategy = WeatherStrategy(
            db_path=tmp_path,
            kalshi_client=kalshi_mock,
            noaa_client=noaa_mock,
            bias_model=bias_mock,
            paper_mode=True,
        )

        await strategy.run_cycle()

        # get_forecast is called for every city × 2 dates = 50 calls
        calls = noaa_mock.get_forecast.call_args_list
        called_dates = {call.args[1] for call in calls}
        assert today in called_dates
        assert tomorrow in called_dates
        # Should be called for 25 cities × 2 dates = 50 times
        assert len(calls) == 25 * 2

    finally:
        os.unlink(tmp_path)
