import asyncio
import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import List, Optional

import aiohttp
import aiosqlite

from src.weather.city_registry import City
from src.weather.db_schema import WEATHER_SCHEMA_SQL, initialize_weather_schema

NWS_BASE = "https://api.weather.gov"
CACHE_TTL_SECONDS = 3600


@dataclass
class Forecast:
    city: str
    target_date: date
    forecast_high: float
    forecast_low: float
    nbm_spread: float
    horizon_hours: int = 24


class NOAAClient:
    def __init__(self, db_path: str = "trading_system.db"):
        self._db_path = db_path
        self._headers = {"User-Agent": "weather-kalshi-bot/1.0 (contact: your@email.com)", "Accept": "application/geo+json"}

    def _parse_forecast(self, periods: List[dict], target_date: date, city_name: str) -> Forecast:
        """Extract high/low from NWS forecast periods for a given date."""
        date_str = target_date.isoformat()
        daytime = [p for p in periods if p["isDaytime"] and p["startTime"][:10] == date_str]
        overnight = [p for p in periods if not p["isDaytime"] and p["startTime"][:10] == date_str]

        high = float(daytime[0]["temperature"]) if daytime else float("nan")
        if math.isnan(high):
            print(f"[NOAAClient] No daytime period found for {city_name} on {target_date}")
        low = float(overnight[0]["temperature"]) if overnight else float("nan")
        if math.isnan(low):
            print(f"[NOAAClient] No overnight period found for {city_name} on {target_date}")
        spread = high - low if (high == high and low == low) else 0.0
        return Forecast(city=city_name, target_date=target_date, forecast_high=high, forecast_low=low, nbm_spread=spread)

    async def _fetch_with_retry(self, session: aiohttp.ClientSession, url: str, max_retries: int = 3) -> dict:
        delay = 1.0
        for attempt in range(max_retries):
            try:
                async with session.get(url, headers=self._headers) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    if resp.status in (500, 502, 503, 504) and attempt < max_retries - 1:
                        await asyncio.sleep(delay)
                        delay *= 2
                        continue
                    resp.raise_for_status()
            except aiohttp.ClientError:
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(delay)
                delay *= 2

    async def get_forecast(self, city: City, target_date: date, horizon_hours: int = 24) -> Forecast:
        """Fetch NWS point forecast, using SQLite cache if fresh."""
        await initialize_weather_schema(self._db_path)

        cached = await self._get_cached(city.name, target_date, horizon_hours)
        if cached:
            return cached

        url = f"{NWS_BASE}/gridpoints/{city.nws_office}/{city.nws_grid_x},{city.nws_grid_y}/forecast"
        async with aiohttp.ClientSession() as session:
            data = await self._fetch_with_retry(session, url)

        periods = data["properties"]["periods"]
        forecast = self._parse_forecast(periods, target_date, city.name)
        await self._cache(forecast, horizon_hours)
        return forecast

    async def _get_cached(self, city: str, target_date: date, horizon_hours: int) -> Optional[Forecast]:
        now_ts = datetime.now(timezone.utc).timestamp()
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            await db.executescript(WEATHER_SCHEMA_SQL)
            row = await (await db.execute(
                "SELECT * FROM weather_forecasts WHERE city=? AND target_date=? AND horizon_hours=?",
                (city, target_date.isoformat(), horizon_hours)
            )).fetchone()
            if not row:
                return None
            fetched_ts = datetime.fromisoformat(row["fetched_at"]).timestamp()
            if now_ts - fetched_ts > CACHE_TTL_SECONDS:
                return None
            def _to_float(v):
                return float(v) if v is not None else float("nan")
            return Forecast(
                city=row["city"], target_date=date.fromisoformat(row["target_date"]),
                forecast_high=_to_float(row["forecast_high"]),
                forecast_low=_to_float(row["forecast_low"]),
                nbm_spread=_to_float(row["nbm_spread"]),
                horizon_hours=row["horizon_hours"]
            )

    async def _cache(self, forecast: Forecast, horizon_hours: int) -> None:
        now = datetime.now(timezone.utc).isoformat()
        async with aiosqlite.connect(self._db_path) as db:
            await db.executescript(WEATHER_SCHEMA_SQL)
            await db.execute(
                """INSERT OR REPLACE INTO weather_forecasts
                   (city, target_date, forecast_high, forecast_low, nbm_spread, horizon_hours, fetched_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (forecast.city, forecast.target_date.isoformat(), forecast.forecast_high,
                 forecast.forecast_low, forecast.nbm_spread, horizon_hours, now)
            )
            await db.commit()
            await db.execute(
                "INSERT OR REPLACE INTO pipeline_metadata VALUES ('last_nws_fetch', ?, ?)",
                (now, now)
            )
            await db.commit()
