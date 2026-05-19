import os
import re
from datetime import date, datetime, timezone
from typing import Optional

import aiosqlite
import requests

from src.weather.city_registry import get_city
from src.weather.db_schema import initialize_weather_schema

BRIER_LOOKBACK = int(os.getenv("WEATHER_BRIER_LOOKBACK", "30"))
BRIER_THRESHOLD = float(os.getenv("WEATHER_BRIER_THRESHOLD", "0.20"))
GLOBAL_MIN_EDGE = float(os.getenv("WEATHER_MIN_EDGE", "0.08"))
THRESHOLD_STEP = 0.03

OPEN_METEO_ARCHIVE_BASE = "https://archive-api.open-meteo.com/v1/archive"


def brier_score(model_prob: float, actual_outcome: int) -> float:
    return (model_prob - actual_outcome) ** 2


class PositionScorer:
    def __init__(self, db_path: str, kalshi_client):
        self._db_path = db_path
        self._kalshi = kalshi_client

    def _extract_threshold(self, title: str) -> Optional[float]:
        match = re.search(r"[>]\s*(\d+(?:\.\d+)?)\s*°", title)
        if match:
            return float(match.group(1))
        match = re.search(r"(\d+(?:\.\d+)?)\s*°?\s*F", title)
        return float(match.group(1)) if match else None

    def _fetch_actual_temp(self, city_name: str, target_date: date, dimension: str) -> Optional[float]:
        """Fetch observed high or low temperature from Open-Meteo archive."""
        try:
            city = get_city(city_name)
        except KeyError:
            print(f"[PositionScorer] Unknown city '{city_name}' — actual_temp not fetched")
            return None
        try:
            date_str = target_date.isoformat()
            resp = requests.get(
                OPEN_METEO_ARCHIVE_BASE,
                params={
                    "latitude": city.lat,
                    "longitude": city.lon,
                    "start_date": date_str,
                    "end_date": date_str,
                    "daily": "temperature_2m_max,temperature_2m_min",
                    "temperature_unit": "fahrenheit",
                    "timezone": "auto",
                },
                timeout=15,
            )
            resp.raise_for_status()
            daily = resp.json().get("daily", {})
            if "high" in dimension.lower():
                vals = daily.get("temperature_2m_max", [])
            else:
                vals = daily.get("temperature_2m_min", [])
            return float(vals[0]) if vals and vals[0] is not None else None
        except Exception as exc:
            print(f"[PositionScorer] Open-Meteo fetch failed for {city_name}/{target_date}: {exc}")
            return None

    async def score_all_open_positions(self) -> list[dict]:
        """
        Sweep all open weather positions regardless of date.
        Score any whose Kalshi market has resolved, fetching the actual
        temperature from Open-Meteo archive and storing it in position_outcomes.
        """
        await initialize_weather_schema(self._db_path)
        results = []
        now = datetime.now(timezone.utc).isoformat()

        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            open_positions = await (await db.execute(
                "SELECT * FROM weather_positions WHERE status='open'"
            )).fetchall()

        async with aiosqlite.connect(self._db_path) as db:
            for pos in open_positions:
                ticker = pos["market_ticker"]
                try:
                    market_resp = await self._kalshi.get_market(ticker)
                    market = market_resp.get("market", {})
                    if market.get("status") not in ("finalized", "settled"):
                        continue

                    result_val = market.get("result", "")
                    actual_outcome = 1 if result_val == "yes" else 0
                    model_prob = pos["model_prob"]
                    score = brier_score(model_prob, actual_outcome)
                    side = "yes" if "yes" in pos["direction"] else "no"
                    entry_cents = pos["entry_price_cents"] or 0
                    pnl = (
                        (100 - entry_cents) / 100.0 * pos["quantity"]
                        if actual_outcome == (1 if side == "yes" else 0)
                        else -entry_cents / 100.0 * pos["quantity"]
                    )

                    target_date = date.fromisoformat(pos["target_date"])
                    actual_temp = self._fetch_actual_temp(pos["city"], target_date, pos["direction"])
                    threshold_temp = self._extract_threshold(market.get("title", ""))

                    row = {
                        "weather_position_id": pos["id"],
                        "city": pos["city"],
                        "date": pos["target_date"],
                        "direction": pos["direction"],
                        "market_ticker": ticker,
                        "market_prob": pos["market_prob"],
                        "model_prob": model_prob,
                        "edge": pos["edge"],
                        "actual_temp": actual_temp,
                        "threshold_temp": threshold_temp,
                        "actual_outcome": actual_outcome,
                        "pnl": pnl,
                        "brier_score": score,
                        "scored_at": now,
                    }
                    results.append(row)

                    await db.execute(
                        """INSERT OR IGNORE INTO position_outcomes
                           (weather_position_id, city, date, direction, market_ticker,
                            market_prob, model_prob, edge, actual_temp, actual_outcome,
                            pnl, brier_score, scored_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (row["weather_position_id"], row["city"], row["date"], row["direction"],
                         row["market_ticker"], row["market_prob"], row["model_prob"], row["edge"],
                         row["actual_temp"], row["actual_outcome"], row["pnl"],
                         row["brier_score"], now)
                    )
                    await db.execute(
                        "UPDATE weather_positions SET status='closed' WHERE id=?", (pos["id"],)
                    )
                except Exception as exc:
                    print(f"[PositionScorer] Error scoring {ticker}: {exc}")
            await db.commit()

        if results:
            await self._update_calibration_stats()
        return results

    async def score_closed_positions(self, target_date: date) -> list[dict]:
        """
        Fetch resolved market results from Kalshi for target_date,
        join with open weather_positions, compute Brier scores, persist to position_outcomes.
        """
        await initialize_weather_schema(self._db_path)
        results = []
        now = datetime.now(timezone.utc).isoformat()

        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            open_positions = await (await db.execute(
                "SELECT * FROM weather_positions WHERE status='open' AND target_date=?",
                (target_date.isoformat(),)
            )).fetchall()

        async with aiosqlite.connect(self._db_path) as db:
            for pos in open_positions:
                ticker = pos["market_ticker"]
                try:
                    market_resp = await self._kalshi.get_market(ticker)
                    market = market_resp.get("market", {})
                    if market.get("status") not in ("finalized", "settled"):
                        continue

                    result_val = market.get("result", "")
                    actual_outcome = 1 if result_val == "yes" else 0
                    model_prob = pos["model_prob"]
                    score = brier_score(model_prob, actual_outcome)
                    side = "yes" if "yes" in pos["direction"] else "no"
                    entry_cents = pos["entry_price_cents"] or 0
                    pnl = (100 - entry_cents) / 100.0 * pos["quantity"] if actual_outcome == (1 if side == "yes" else 0) else -entry_cents / 100.0 * pos["quantity"]

                    actual_temp = self._fetch_actual_temp(pos["city"], target_date, pos["direction"])

                    row = {
                        "weather_position_id": pos["id"],
                        "city": pos["city"],
                        "date": target_date.isoformat(),
                        "direction": pos["direction"],
                        "market_ticker": ticker,
                        "market_prob": pos["market_prob"],
                        "model_prob": model_prob,
                        "edge": pos["edge"],
                        "actual_temp": actual_temp,
                        "actual_outcome": actual_outcome,
                        "pnl": pnl,
                        "brier_score": score,
                        "scored_at": now,
                    }
                    results.append(row)

                    await db.execute(
                        """INSERT OR IGNORE INTO position_outcomes
                           (weather_position_id, city, date, direction, market_ticker,
                            market_prob, model_prob, edge, actual_temp, actual_outcome,
                            pnl, brier_score, scored_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (row["weather_position_id"], row["city"], row["date"], row["direction"],
                         row["market_ticker"], row["market_prob"], row["model_prob"], row["edge"],
                         row["actual_temp"], row["actual_outcome"], row["pnl"],
                         row["brier_score"], now)
                    )
                    await db.execute(
                        "UPDATE weather_positions SET status='closed' WHERE id=?", (pos["id"],)
                    )
                except Exception as exc:
                    print(f"[PositionScorer] Error scoring {ticker}: {exc}")
            await db.commit()

        await self._update_calibration_stats()
        return results

    async def _update_calibration_stats(self) -> None:
        await initialize_weather_schema(self._db_path)
        now = datetime.now(timezone.utc).isoformat()
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cities = await (await db.execute("SELECT DISTINCT city FROM position_outcomes")).fetchall()

            for city_row in cities:
                city = city_row[0]
                rows = await (await db.execute(
                    "SELECT model_prob, actual_outcome, edge "
                    "FROM position_outcomes WHERE city=? ORDER BY scored_at DESC LIMIT ?",
                    (city, BRIER_LOOKBACK)
                )).fetchall()
                if not rows:
                    continue
                brier_scores = [brier_score(r["model_prob"], r["actual_outcome"]) for r in rows]
                rolling_brier = sum(brier_scores) / len(brier_scores)
                edge_realized = sum(1 for r in rows if (r["model_prob"] > 0.5) == bool(r["actual_outcome"])) / len(rows)

                prev = await (await db.execute(
                    "SELECT active_min_edge, threshold_raised_at FROM calibration_stats WHERE city=? ORDER BY computed_at DESC LIMIT 1",
                    (city,)
                )).fetchone()
                current_min_edge = prev["active_min_edge"] if prev else GLOBAL_MIN_EDGE
                threshold_raised_at = prev["threshold_raised_at"] if prev else None

                await db.execute(
                    """INSERT INTO calibration_stats
                       (city, computed_at, rolling_brier_score, edge_realization_rate, trade_count, active_min_edge, threshold_raised_at)
                       VALUES (?,?,?,?,?,?,?)""",
                    (city, now, rolling_brier, edge_realized, len(rows), current_min_edge, threshold_raised_at)
                )
            await db.commit()

        await self.adapt_thresholds()

    def _compute_threshold_adjustments(self, stats: dict, brier_threshold: float, step: float) -> dict:
        result = {}
        for city, s in stats.items():
            current = s["current_min_edge"]
            if s["rolling_brier"] > brier_threshold and s["weeks_above_threshold"] >= 2:
                result[city] = round(current + step, 4)
            else:
                result[city] = current
        return result

    async def adapt_thresholds(self) -> dict:
        """Auto-raise per-city min_edge when rolling Brier exceeds threshold for 2+ weeks."""
        await initialize_weather_schema(self._db_path)
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await (await db.execute(
                "SELECT city, rolling_brier_score, active_min_edge, threshold_raised_at "
                "FROM calibration_stats ORDER BY city, computed_at DESC"
            )).fetchall()

        # Group rows by city (already ordered most-recent first per city)
        city_rows: dict[str, list] = {}
        for row in rows:
            city_rows.setdefault(row["city"], []).append(row)

        city_stats: dict = {}
        for city, city_history in city_rows.items():
            latest = city_history[0]
            # Count consecutive weeks above threshold from most recent backward
            streak = 0
            for r in city_history:
                if r["rolling_brier_score"] > BRIER_THRESHOLD:
                    streak += 1
                else:
                    break
            city_stats[city] = {
                "rolling_brier": latest["rolling_brier_score"],
                "current_min_edge": latest["active_min_edge"],
                "weeks_above_threshold": streak,
                "threshold_raised_at": latest["threshold_raised_at"],
            }

        changes = self._compute_threshold_adjustments(city_stats, BRIER_THRESHOLD, THRESHOLD_STEP)
        now = datetime.now(timezone.utc).isoformat()

        async with aiosqlite.connect(self._db_path) as db:
            for city, new_edge in changes.items():
                if new_edge != city_stats.get(city, {}).get("current_min_edge"):
                    await db.execute(
                        "UPDATE calibration_stats SET active_min_edge=?, threshold_raised_at=? "
                        "WHERE city=? AND computed_at=(SELECT MAX(computed_at) FROM calibration_stats WHERE city=?)",
                        (new_edge, now, city, city)
                    )
            await db.commit()
        return changes

    async def get_calibration_report(self) -> list[dict]:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await (await db.execute(
                """SELECT city, rolling_brier_score, edge_realization_rate, trade_count,
                          active_min_edge, threshold_raised_at, computed_at
                   FROM calibration_stats
                   WHERE computed_at = (SELECT MAX(computed_at) FROM calibration_stats cs2 WHERE cs2.city=calibration_stats.city)
                   ORDER BY city"""
            )).fetchall()
        return [dict(r) for r in rows]
