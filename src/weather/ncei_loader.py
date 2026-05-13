import asyncio
from datetime import date

import pandas as pd
import requests

OPEN_METEO_ARCHIVE_BASE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_BASE = "https://historical-forecast-api.open-meteo.com/v1/forecast"


class NCEILoader:
    """
    Fetches historical temperature actuals and forecasts from Open-Meteo (free, no API key).
    Actuals: Open-Meteo archive API (observed station data).
    Forecasts: Open-Meteo historical forecast API (archived model runs, 2022-present).
    Uses requests (via asyncio.to_thread) to avoid SSL/timeout issues on macOS.
    """

    def __init__(self, ncei_api_key: str = ""):
        # ncei_api_key kept for backwards compatibility but no longer used
        pass

    def _fetch_open_meteo(self, lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
        """Fetch daily high/low temps from Open-Meteo archive API (no key, no rate limit)."""
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "daily": "temperature_2m_max,temperature_2m_min",
            "temperature_unit": "fahrenheit",
            "timezone": "auto",
        }
        resp = requests.get(OPEN_METEO_ARCHIVE_BASE, params=params, timeout=30)
        resp.raise_for_status()
        raw = resp.json()
        daily = raw.get("daily", {})
        times = daily.get("time", [])
        highs = daily.get("temperature_2m_max", [])
        lows = daily.get("temperature_2m_min", [])
        rows = []
        for t, h, l in zip(times, highs, lows):
            if h is None or l is None:
                continue
            rows.append({"date": date.fromisoformat(t), "actual_high": float(h), "actual_low": float(l)})
        if not rows:
            return pd.DataFrame(columns=["date", "actual_high", "actual_low"])
        return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    def _fetch_open_meteo_forecasts(self, lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
        """Fetch daily forecast high/low + precip/wind from Open-Meteo historical forecast API."""
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,windspeed_10m_max",
            "temperature_unit": "fahrenheit",
            "windspeed_unit": "mph",
            "timezone": "auto",
        }
        resp = requests.get(OPEN_METEO_FORECAST_BASE, params=params, timeout=30)
        resp.raise_for_status()
        raw = resp.json()
        daily = raw.get("daily", {})
        times = daily.get("time", [])
        highs = daily.get("temperature_2m_max", [])
        lows = daily.get("temperature_2m_min", [])
        precips = daily.get("precipitation_probability_max", [])
        winds = daily.get("windspeed_10m_max", [])
        rows = []
        for i, t in enumerate(times):
            h = highs[i] if i < len(highs) else None
            l = lows[i] if i < len(lows) else None
            if h is None or l is None:
                continue
            rows.append({
                "date": date.fromisoformat(t),
                "forecast_high": float(h),
                "forecast_low": float(l),
                "precip_probability": float(precips[i]) if i < len(precips) and precips[i] is not None else 0.0,
                "windspeed_max": float(winds[i]) if i < len(winds) and winds[i] is not None else 0.0,
            })
        if not rows:
            return pd.DataFrame(columns=["date", "forecast_high", "forecast_low", "nbm_spread", "precip_probability", "windspeed_max"])
        df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
        df["nbm_spread"] = df["forecast_high"] - df["forecast_low"]
        return df

    def _merge_training_table(self, actuals: pd.DataFrame, forecasts: pd.DataFrame, city: str) -> pd.DataFrame:
        """Join actuals and forecasts; compute error columns and date features."""
        df = actuals.merge(forecasts, on="date", how="inner")
        df["city"] = city
        df["error_high"] = df["actual_high"] - df["forecast_high"]
        df["error_low"] = df["actual_low"] - df["forecast_low"]
        df["day_of_year"] = df["date"].apply(lambda d: d.timetuple().tm_yday)
        df["month"] = df["date"].apply(lambda d: d.month)
        df["day_of_week"] = df["date"].apply(lambda d: d.weekday())
        df["horizon_hours"] = 24
        if "precip_probability" not in df.columns:
            df["precip_probability"] = 0.0
        if "windspeed_max" not in df.columns:
            df["windspeed_max"] = 0.0
        return df

    async def fetch_actuals(self, city_name: str, lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
        """Fetch daily high/low actuals from Open-Meteo for the full date range in one call."""
        try:
            df = await asyncio.to_thread(self._fetch_open_meteo, lat, lon, start, end)
            print(f"  {city_name}: {len(df)} actual records from Open-Meteo")
            return df
        except Exception as exc:
            print(f"[NCEILoader] Open-Meteo actuals fetch failed for {city_name}: {exc}")
            return pd.DataFrame(columns=["date", "actual_high", "actual_low"])

    async def fetch_forecast_history(self, city_name: str, lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
        """Fetch archived model forecast high/low from Open-Meteo historical forecast API."""
        try:
            df = await asyncio.to_thread(self._fetch_open_meteo_forecasts, lat, lon, start, end)
            print(f"  {city_name}: {len(df)} forecast records from Open-Meteo historical")
            return df
        except Exception as exc:
            print(f"[NCEILoader] Open-Meteo forecast fetch failed for {city_name}: {exc}")
            return pd.DataFrame(columns=["date", "forecast_high", "forecast_low", "nbm_spread"])

    async def build_training_table(self, cities: list, start: date, end: date) -> pd.DataFrame:
        """Build full training dataset for all cities."""
        frames = []
        for city in cities:
            print(f"Fetching {city.name}...")
            actuals = await self.fetch_actuals(city.name, city.lat, city.lon, start, end)
            forecasts = await self.fetch_forecast_history(city.name, city.lat, city.lon, start, end)
            merged = self._merge_training_table(actuals, forecasts, city.name)
            if len(merged) > 0:
                print(f"  {city.name}: {len(merged)} training rows")
            frames.append(merged)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
