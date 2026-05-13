import asyncio
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Optional

import aiosqlite
import requests

from src.weather.city_registry import City
from src.weather.db_schema import WEATHER_SCHEMA_SQL, initialize_weather_schema

OPEN_METEO_FORECAST_BASE = "https://api.open-meteo.com/v1/forecast"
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
    """
    Fetches live temperature forecasts from Open-Meteo (free, no API key).
    Uses the same source as training data, eliminating train/serve mismatch.
    """

    def __init__(self, db_path: str = "trading_system.db"):
        self._db_path = db_path

    def _fetch_open_meteo_forecast(self, lat: float, lon: float, target_date: date) -> Optional[Forecast]:
        """Fetch today + tomorrow forecast from Open-Meteo and extract target date."""
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": "temperature_2m_max,temperature_2m_min",
            "temperature_unit": "fahrenheit",
            "timezone": "auto",
            "forecast_days": 3,
        }
        resp = requests.get(OPEN_METEO_FORECAST_BASE, params=params, timeout=30)
        resp.raise_for_status()
        raw = resp.json()
        daily = raw.get("daily", {})
        times = daily.get("time", [])
        highs = daily.get("temperature_2m_max", [])
        lows = daily.get("temperature_2m_min", [])
        target_str = target_date.isoformat()
        for t, h, l in zip(times, highs, lows):
            if t == target_str and h is not None and l is not None:
                high = float(h)
                low = float(l)
                return (high, low)
        return None

    async def get_forecast(self, city: City, target_date: date, horizon_hours: int = 24) -> Forecast:
        """Fetch Open-Meteo forecast for city/date, using SQLite cache if fresh."""
        await initialize_weather_schema(self._db_path)

        cached = await self._get_cached(city.name, target_date, horizon_hours)
        if cached:
            return cached

        result = await asyncio.to_thread(
            self._fetch_open_meteo_forecast, city.lat, city.lon, target_date
        )
        if result is None:
            raise ValueError(f"Open-Meteo returned no data for {city.name} on {target_date}")

        high, low = result
        spread = high - low
        forecast = Forecast(
            city=city.name, target_date=target_date,
            forecast_high=high, forecast_low=low,
            nbm_spread=spread, horizon_hours=horizon_hours,
        )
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
                horizon_hours=row["horizon_hours"],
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
