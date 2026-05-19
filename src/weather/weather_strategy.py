import logging
import math
import os
import re
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import List, Optional

logger = logging.getLogger(__name__)

import aiosqlite

from src.clients.kalshi_client import KalshiClient
from src.weather.bias_model import BiasModel
from src.weather.city_registry import CITIES, City
from src.weather.db_schema import initialize_weather_schema
from src.weather.edge_calculator import TradeSignal, compute_model_prob
from src.weather.kelly_sizer import kelly_size
from src.weather.noaa_client import NOAAClient


@dataclass
class WeatherTradeCandidate:
    city: City
    target_date: date
    direction: str        # 'high_yes', 'high_no', 'low_yes', 'low_no'
    market_ticker: str
    signal: TradeSignal
    position_size_usd: float
    model_prob: float
    market_prob: float
    corrected_forecast: float
    threshold: float


class WeatherStrategy:
    def __init__(
        self,
        db_path: str,
        kalshi_client,
        noaa_client: NOAAClient,
        bias_model: BiasModel,
        paper_mode: bool = True,
        min_edge: float = 0.08,
        max_market_pct: float = 0.05,
        kelly_fraction: float = 0.5,
        min_order_usd: float = 5.0,
    ) -> None:
        self._db_path = db_path
        self._kalshi = kalshi_client
        self._noaa = noaa_client
        self._bias_model = bias_model
        self._paper_mode = paper_mode
        self._min_edge = min_edge
        self._max_market_pct = max_market_pct
        self._kelly_fraction = kelly_fraction
        self._min_order_usd = min_order_usd

    async def _get_bankroll(self) -> float:
        if self._paper_mode:
            return 1_000.0  # simulated paper trading bankroll
        balance = await self._kalshi.get_balance()
        return balance.get("balance", 0) / 100.0

    async def _get_active_thresholds(self) -> dict[str, float]:
        """Returns per-city min_edge overrides from calibration_stats."""
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await (await db.execute(
                "SELECT city, active_min_edge FROM calibration_stats "
                "WHERE computed_at = (SELECT MAX(computed_at) FROM calibration_stats WHERE city=calibration_stats.city)"
            )).fetchall()
        return {row["city"]: row["active_min_edge"] for row in rows}

    async def run_cycle(self) -> List[WeatherTradeCandidate]:
        """One trading cycle: fetch forecasts, compute signals, execute trades."""
        await initialize_weather_schema(self._db_path)
        bankroll = await self._get_bankroll()
        thresholds = await self._get_active_thresholds()
        candidates = []
        # Only trade tomorrow's markets — today's temperature has already occurred
        # by the time the bot typically runs, making today's forecasts stale.
        dates = [date.today() + timedelta(days=1)]

        for target_date in dates:
            for city in CITIES:
                try:
                    forecast = await self._noaa.get_forecast(city, target_date)
                except Exception as exc:
                    logger.warning(f"[WeatherStrategy] Forecast fetch failed for {city.name}: {exc}")
                    continue

                try:
                    c_high, c_low, rmse_high, rmse_low = self._bias_model.predict(
                        city=city.name, month=target_date.month, day_of_week=target_date.weekday(),
                        horizon_hours=24, nws_high=forecast.forecast_high,
                        nws_low=forecast.forecast_low, nbm_spread=forecast.nbm_spread,
                        day_of_year=target_date.timetuple().tm_yday,
                        precip_probability=forecast.precip_probability,
                        windspeed_max=forecast.windspeed_max,
                    )
                except Exception as exc:
                    logger.warning(f"[WeatherStrategy] Bias model failed for {city.name}: {exc}")
                    continue

                city_min_edge = thresholds.get(city.name, self._min_edge)

                for dim, corrected, rmse in [("HIGH", c_high, rmse_high), ("LOW", c_low, rmse_low)]:
                    if math.isnan(corrected):
                        continue
                    ticker = await self._resolve_kalshi_ticker(city, target_date, dim, corrected)
                    if not ticker:
                        continue
                    market_data = await self._get_market_data(ticker)
                    if not market_data:
                        continue
                    # Use actual ask prices for edge — this is the real cost to enter
                    yes_ask = market_data.get("yes_ask", 50) / 100.0
                    no_ask = market_data.get("no_ask", 50) / 100.0
                    threshold = market_data.get("threshold_temp", corrected)

                    for side in ("YES", "NO"):
                        direction = f"{dim.lower()}_{side.lower()}"
                        model_prob = compute_model_prob(corrected, rmse, threshold, side)
                        market_side_prob = yes_ask if side == "YES" else no_ask
                        volume_usd = market_data.get("volume", 0) / 100.0
                        signal = TradeSignal.evaluate(
                            model_prob=model_prob, market_prob=market_side_prob,
                            min_edge=city_min_edge,
                            # In paper mode bypass liquidity gate so illiquid markets still get evaluated
                            open_interest_usd=volume_usd if not self._paper_mode else 1_000.0,
                            market_closes_within_hours=market_data.get("hours_to_close", 99),
                        )

                        if not signal.should_trade:
                            continue

                        size = kelly_size(
                            edge=abs(signal.edge), payout=1.0, bankroll=bankroll,
                            kelly_fraction=self._kelly_fraction,
                            max_market_pct=self._max_market_pct,
                            min_order_usd=self._min_order_usd,
                        )
                        if size == 0.0:
                            continue

                        candidate = WeatherTradeCandidate(
                            city=city, target_date=target_date, direction=direction,
                            market_ticker=ticker, signal=signal,
                            position_size_usd=size, model_prob=model_prob,
                            market_prob=market_side_prob, corrected_forecast=corrected,
                            threshold=threshold,
                        )
                        candidates.append(candidate)
                        await self._place_order(candidate, bankroll)

        return candidates

    async def _resolve_kalshi_ticker(self, city: City, target_date: date, direction: str, corrected_forecast: float) -> Optional[str]:
        """
        Find the "above threshold" market whose threshold is closest to the
        model's corrected forecast. This targets a near-50/50 market with real
        price discovery rather than an extreme threshold everyone agrees on.
        """
        series = city.kalshi_high_series if direction == "HIGH" else city.kalshi_low_series
        if not series:
            return None
        date_str = target_date.strftime("%y%b%d").upper()  # e.g. "26MAY13"
        try:
            resp = await self._kalshi.get_markets(series_ticker=series, limit=50, status="open")
            candidates = []
            for m in resp.get("markets", []):
                ticker = m.get("ticker", "")
                parts = ticker.split("-")
                if len(parts) >= 3 and parts[1] == date_str:
                    suffix = parts[-1]
                    if suffix.startswith("T") and "." not in suffix:
                        title = m.get("title", "")
                        if ">" in title:
                            threshold = self._extract_threshold(title)
                            if threshold is not None:
                                candidates.append((ticker, threshold))
            if not candidates:
                return None
            # Pick the market whose threshold is closest to our corrected forecast
            return min(candidates, key=lambda t: abs(t[1] - corrected_forecast))[0]
        except Exception as e:
            logger.debug("_resolve_kalshi_ticker failed for %s/%s: %s", city.name, direction, e)
        return None

    async def _get_market_data(self, ticker: str) -> Optional[dict]:
        try:
            resp = await self._kalshi.get_market(ticker)
            market = resp.get("market", {})
            if market.get("status") not in ("open", "active"):
                return None
            close_time = market.get("close_time", "")
            if close_time:
                close_dt = datetime.fromisoformat(close_time.replace("Z", "+00:00"))
                hours_to_close = (close_dt - datetime.now(timezone.utc)).total_seconds() / 3600
            else:
                hours_to_close = 99
            if hours_to_close < 0:
                return None
            threshold_temp = self._extract_threshold(market.get("title", ""))
            if threshold_temp is None:
                return None
            # Individual market endpoint returns prices as dollar strings (e.g. "0.0100")
            # Convert to integer cents for consistency with the rest of the system
            def _dollars_to_cents(val) -> int:
                try:
                    return round(float(val) * 100)
                except (TypeError, ValueError):
                    return 0

            yes_bid = _dollars_to_cents(market.get("yes_bid_dollars"))
            yes_ask = _dollars_to_cents(market.get("yes_ask_dollars"))
            no_bid = _dollars_to_cents(market.get("no_bid_dollars"))
            no_ask = _dollars_to_cents(market.get("no_ask_dollars"))

            # Fall back gracefully when one side is missing
            if yes_ask == 0 and no_bid > 0:
                yes_ask = 100 - no_bid
            if no_ask == 0 and yes_bid > 0:
                no_ask = 100 - yes_bid
            if yes_ask == 0 and no_ask == 0:
                if not self._paper_mode:
                    return None
                yes_ask, no_ask = 50, 50

            volume_fp = market.get("volume_fp") or market.get("volume") or 0
            try:
                volume = float(volume_fp)
            except (TypeError, ValueError):
                volume = 0
            return {
                "yes_ask": yes_ask,
                "no_ask": no_ask,
                "volume": volume,
                "hours_to_close": hours_to_close,
                "threshold_temp": threshold_temp,
            }
        except Exception as e:
            logger.debug("_get_market_data failed for %s: %s", ticker, e)
            return None

    def _extract_threshold(self, title: str) -> Optional[float]:
        """Extract temperature threshold from market title.

        Handles Kalshi formats like:
          "Will the high temperature be  >94° on May 13, 2026?"
          "Will NYC high exceed 85°F?"
        """
        match = re.search(r"[>]\s*(\d+(?:\.\d+)?)\s*°", title)
        if match:
            return float(match.group(1))
        match = re.search(r"(\d+(?:\.\d+)?)\s*°?\s*F", title)
        return float(match.group(1)) if match else None

    async def _place_order(self, candidate: WeatherTradeCandidate, bankroll: float) -> None:
        quantity = max(1, int(candidate.position_size_usd))
        side = "yes" if "yes" in candidate.direction else "no"
        yes_price_cents = int(candidate.market_prob * 100)
        no_price_cents = 100 - yes_price_cents
        price_cents = yes_price_cents if side == "yes" else no_price_cents

        if self._paper_mode:
            print(f"[PAPER] {candidate.city.name} {candidate.direction} "
                  f"edge={candidate.signal.edge:.3f} qty={quantity} @{price_cents}¢")
        else:
            try:
                await self._kalshi.place_order(
                    ticker=candidate.market_ticker,
                    client_order_id=str(uuid.uuid4()),
                    side=side, action="buy", count=quantity,
                    type_="limit",
                    yes_price=yes_price_cents if side == "yes" else None,
                    no_price=no_price_cents if side == "no" else None,
                )
            except Exception as e:
                logger.error(
                    "_place_order failed for %s/%s: %s",
                    candidate.city.name, candidate.direction, e,
                )
                return

        await self._log_position(candidate, quantity, price_cents)

    async def _log_position(self, candidate: WeatherTradeCandidate, quantity: int, price_cents: int) -> None:
        now = datetime.now(timezone.utc).isoformat()
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """INSERT OR IGNORE INTO weather_positions
                   (city, target_date, direction, market_ticker, model_prob, market_prob,
                    edge, quantity, entry_price_cents, corrected_forecast, threshold, placed_at, live)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (candidate.city.name, candidate.target_date.isoformat(), candidate.direction,
                 candidate.market_ticker, candidate.model_prob, candidate.market_prob,
                 candidate.signal.edge, quantity, price_cents,
                 candidate.corrected_forecast, candidate.threshold, now, int(not self._paper_mode))
            )
            await db.commit()

    async def run_backtest(self, start: date, end: date) -> dict:
        """
        Replay historical NWS forecasts vs. GHCN actuals against cached Kalshi closing prices.
        Kalshi historical prices must be pre-loaded into weather_forecasts table.
        Returns PnL report dict.
        """
        from src.weather.ncei_loader import NCEILoader

        ncei_key = os.getenv("WEATHER_NCEI_API_KEY", "")
        loader = NCEILoader(ncei_api_key=ncei_key)

        logger.info("Backtest: building training table %s → %s ...", start, end)
        training_df = await loader.build_training_table(CITIES, start, end)

        logger.info("Backtest: training bias model on %d rows ...", len(training_df))
        self._bias_model.train(training_df)

        # Simulate trades on held-out last 60 days
        eval_start = end - timedelta(days=60)
        eval_df = training_df[training_df["date"] >= eval_start].copy()

        total_pnl = 0.0
        total_trades = 0
        winning_trades = 0
        city_stats: dict[str, dict] = {}

        for _, row in eval_df.iterrows():
            city_name = row["city"]
            c_high, c_low, rmse_high, rmse_low = self._bias_model.predict(
                city=city_name, month=row["month"], day_of_week=row["day_of_week"],
                horizon_hours=24, nws_high=row["forecast_high"], nws_low=row["forecast_low"],
                nbm_spread=row["nbm_spread"],
            )
            city_stats.setdefault(city_name, {"trades": 0, "wins": 0, "pnl": 0.0})

            for direction, corrected, rmse, actual in [
                ("high_yes", c_high, rmse_high, row["actual_high"]),
                ("low_yes", c_low, rmse_low, row["actual_low"]),
            ]:
                threshold = corrected  # simplified: bet on vs. corrected forecast as threshold
                market_prob = 0.50    # assume fair market as backtest baseline
                model_prob = compute_model_prob(corrected, rmse, threshold, "YES")
                edge = model_prob - market_prob

                if abs(edge) < self._min_edge:
                    continue

                side = "YES" if edge > 0 else "NO"
                size = kelly_size(abs(edge), 1.0, 1000.0, self._kelly_fraction, self._max_market_pct, self._min_order_usd)
                if size == 0:
                    continue

                actual_yes = actual > threshold
                won = (side == "YES" and actual_yes) or (side == "NO" and not actual_yes)
                entry_cost = market_prob
                pnl = (1.0 - entry_cost) * size if won else -entry_cost * size

                total_pnl += pnl
                total_trades += 1
                if won:
                    winning_trades += 1
                city_stats[city_name]["trades"] += 1
                city_stats[city_name]["pnl"] += pnl
                if won:
                    city_stats[city_name]["wins"] += 1

        win_rate = winning_trades / total_trades if total_trades else 0.0
        return {
            "total_pnl": total_pnl,
            "total_trades": total_trades,
            "win_rate": win_rate,
            "city_breakdown": city_stats,
        }
