from datetime import date

import aiohttp
import pandas as pd

NCEI_BASE = "https://www.ncei.noaa.gov/cdo-web/api/v2"
IEM_MOS_BASE = "https://mesonet.agron.iastate.edu/api/1/mos.json"


class NCEILoader:
    """
    Fetches historical temperature actuals from NCEI GHCN-Daily and
    historical NWS-proxy forecasts from IEM GFS MOS archive.

    NOTE: IEM MOS endpoint parameters should be verified against the live
    API during implementation — the station and runtime format may differ
    from what is shown here. See: https://mesonet.agron.iastate.edu/api/1/
    """

    def __init__(self, ncei_api_key: str):
        self._ncei_key = ncei_api_key

    def _parse_ghcn(self, raw: dict) -> pd.DataFrame:
        """Parse NCEI CDO GHCND response into a daily high/low DataFrame."""
        records: dict[str, dict] = {}
        for item in raw.get("results", []):
            d = item["date"][:10]
            records.setdefault(d, {})
            if item["datatype"] == "TMAX":
                records[d]["actual_high"] = float(item["value"])
            elif item["datatype"] == "TMIN":
                records[d]["actual_low"] = float(item["value"])
        if not records:
            return pd.DataFrame(columns=["date", "actual_high", "actual_low"])
        rows = [{"date": date.fromisoformat(d), **v} for d, v in records.items()
                if "actual_high" in v and "actual_low" in v]
        return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    def _parse_iem_mos(self, raw: dict) -> pd.DataFrame:
        """Parse IEM GFS MOS response into a daily forecast high/low DataFrame.

        IEM returns 3-hourly forecast periods keyed by ftime_utc with a tmp
        (instantaneous temperature in °F) field. We aggregate to daily high/low
        by grouping on the local date of each forecast hour.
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

    async def fetch_actuals(self, city_name: str, ghcn_station_id: str, start: date, end: date) -> pd.DataFrame:
        """Fetch GHCN-Daily max/min temps from NCEI CDO API.

        NCEI limits requests to 1 year per call, so we chunk by year and concatenate.
        """
        from datetime import timedelta

        all_results = []
        # Split into yearly chunks — NCEI rejects ranges > 365 days
        chunk_start = start
        timeout = aiohttp.ClientTimeout(total=30)
        async with aiohttp.ClientSession(headers={"token": self._ncei_key}, timeout=timeout) as session:
            while chunk_start <= end:
                chunk_end = min(
                    date(chunk_start.year, 12, 31),
                    end,
                )
                base_url = (
                    f"{NCEI_BASE}/data"
                    f"?datasetid=GHCND"
                    f"&stationid=GHCND:{ghcn_station_id}"
                    f"&datatypeid=TMAX,TMIN"
                    f"&startdate={chunk_start.isoformat()}"
                    f"&enddate={chunk_end.isoformat()}"
                    f"&units=standard"
                    f"&limit=1000"
                )
                offset = 1
                while True:
                    url = f"{base_url}&offset={offset}"
                    try:
                        async with session.get(url) as resp:
                            resp.raise_for_status()
                            raw = await resp.json()
                    except Exception as exc:
                        print(f"[NCEILoader] GHCN fetch failed for {city_name} {chunk_start}–{chunk_end}: {exc}")
                        break
                    results = raw.get("results", [])
                    all_results.extend(results)
                    if len(results) < 1000:
                        break
                    offset += 1000
                # Advance to next year
                chunk_start = date(chunk_start.year + 1, 1, 1)
        return self._parse_ghcn({"results": all_results})

    async def fetch_iem_mos_forecasts(self, iem_station_id: str, start: date, end: date) -> pd.DataFrame:
        """
        Fetch GFS MOS forecast archive from IEM as NWS forecast proxy.
        Makes one request per month in the date range.
        Verify exact parameter format against https://mesonet.agron.iastate.edu/api/1/
        """
        frames = []
        current = start.replace(day=1)
        timeout = aiohttp.ClientTimeout(total=30)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            while current <= end:
                url = (
                    f"{IEM_MOS_BASE}"
                    f"?station={iem_station_id}"
                    f"&runtime={current.isoformat()}T12:00:00Z"
                    f"&model=GFS"
                )
                try:
                    async with session.get(url) as resp:
                        if resp.status == 200:
                            raw = await resp.json()
                            frames.append(self._parse_iem_mos(raw))
                except Exception as exc:
                    print(f"[NCEILoader] IEM MOS fetch failed for {iem_station_id} {current}: {exc}")
                # advance to next month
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
            actuals = await self.fetch_actuals(city.name, city.ghcn_station_id, start, end)
            forecasts = await self.fetch_iem_mos_forecasts(city.iem_station_id, start, end)
            merged = self._merge_training_table(actuals, forecasts, city.name)
            frames.append(merged)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
