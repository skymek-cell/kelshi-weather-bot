import asyncio
from datetime import date

import pandas as pd
import requests

OPEN_METEO_BASE = "https://archive-api.open-meteo.com/v1/archive"
IEM_MOS_BASE = "https://mesonet.agron.iastate.edu/api/1/mos.json"


class NCEILoader:
    """
    Fetches historical temperature actuals from Open-Meteo (free, no API key)
    and historical NWS-proxy forecasts from IEM GFS MOS archive.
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
        resp = requests.get(OPEN_METEO_BASE, params=params, timeout=30)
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

    def _parse_iem_mos(self, raw: dict) -> pd.DataFrame:
        """Parse IEM GFS MOS response into a daily forecast high/low DataFrame.

        IEM returns 3-hourly forecast periods with a tmp (instantaneous °F) field.
        We aggregate to daily high/low by grouping on the date of each forecast hour.
        """
        rows = []
        for item in raw.get("data", []):
            ftime = item.get("ftime_utc") or item.get("ftime") or item.get("valid")
            tmp = item.get("tmp")
            if ftime is None or tmp is None:
                continue
            try:
                d = pd.to_datetime(ftime).date()
                rows.append({"date": d, "tmp": float(tmp)})
            except Exception:
                continue
        if not rows:
            return pd.DataFrame(columns=["date", "forecast_high", "forecast_low", "nbm_spread"])
        df = pd.DataFrame(rows)
        daily = df.groupby("date")["tmp"].agg(forecast_high="max", forecast_low="min").reset_index()
        daily["nbm_spread"] = daily["forecast_high"] - daily["forecast_low"]
        return daily.sort_values("date").reset_index(drop=True)

    def _merge_training_table(self, actuals: pd.DataFrame, forecasts: pd.DataFrame, city: str) -> pd.DataFrame:
        """Join actuals and forecasts; compute error columns and date features."""
        df = actuals.merge(forecasts, on="date", how="inner")
        df["city"] = city
        df["error_high"] = df["actual_high"] - df["forecast_high"]
        df["error_low"] = df["actual_low"] - df["forecast_low"]
        df["month"] = df["date"].apply(lambda d: d.month)
        df["day_of_week"] = df["date"].apply(lambda d: d.weekday())
        df["horizon_hours"] = 24
        return df

    def _fetch_iem_month(self, iem_station_id: str, month_date: date) -> dict:
        """Fetch one month of IEM MOS forecasts synchronously."""
        url = (
            f"{IEM_MOS_BASE}"
            f"?station={iem_station_id}"
            f"&runtime={month_date.isoformat()}T12:00:00Z"
            f"&model=GFS"
        )
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        return resp.json()

    async def fetch_actuals(self, city_name: str, lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
        """Fetch daily high/low actuals from Open-Meteo for the full date range in one call."""
        try:
            df = await asyncio.to_thread(self._fetch_open_meteo, lat, lon, start, end)
            print(f"  {city_name}: {len(df)} actual records from Open-Meteo")
            return df
        except Exception as exc:
            print(f"[NCEILoader] Open-Meteo fetch failed for {city_name}: {exc}")
            return pd.DataFrame(columns=["date", "actual_high", "actual_low"])

    async def fetch_iem_mos_forecasts(self, iem_station_id: str, start: date, end: date) -> pd.DataFrame:
        """Fetch GFS MOS forecast archive from IEM, one request per month."""
        frames = []
        current = start.replace(day=1)
        while current <= end:
            try:
                raw = await asyncio.to_thread(self._fetch_iem_month, iem_station_id, current)
                frames.append(self._parse_iem_mos(raw))
            except Exception as exc:
                print(f"[NCEILoader] IEM MOS fetch failed for {iem_station_id} {current}: {exc}")
            if current.month == 12:
                current = current.replace(year=current.year + 1, month=1)
            else:
                current = current.replace(month=current.month + 1)
        if not frames:
            return pd.DataFrame(columns=["date", "forecast_high", "forecast_low", "nbm_spread"])
        return pd.concat(frames, ignore_index=True).drop_duplicates("date").sort_values("date").reset_index(drop=True)

    async def build_training_table(self, cities: list, start: date, end: date) -> pd.DataFrame:
        """Build full training dataset for all cities."""
        frames = []
        for city in cities:
            print(f"Fetching {city.name}...")
            actuals = await self.fetch_actuals(city.name, city.lat, city.lon, start, end)
            forecasts = await self.fetch_iem_mos_forecasts(city.iem_station_id, start, end)
            merged = self._merge_training_table(actuals, forecasts, city.name)
            if len(merged) > 0:
                print(f"  {city.name}: {len(merged)} training rows")
            frames.append(merged)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
