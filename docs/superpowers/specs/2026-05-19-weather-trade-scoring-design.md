# Weather Trade Scoring — Auto-Sweep Design

**Date:** 2026-05-19  
**Status:** Approved

## Problem

`position_outcomes.actual_temp` is never populated. The scorer only captures the binary win/loss from Kalshi's result field, not the temperature that resolved the market. Scoring is also entirely manual and date-scoped, requiring the OpenClaw agent to know which specific date to pass. Positions from past dates can be silently skipped.

## Solution Summary

Replace the single-date `score_closed_positions(target_date)` call path with an auto-sweep `score_all_open_positions()` that processes every open position regardless of date. For each resolved market, fetch the precise actual temperature from Open-Meteo archive and store it alongside the binary Kalshi result. The CLI command requires no arguments — the agent runs `python cli.py score-positions` daily.

## Architecture

### `src/weather/position_scorer.py`

**New method: `score_all_open_positions()`**

- Queries `weather_positions WHERE status='open'` — all dates, all cities
- For each position, calls `kalshi.get_market(ticker)`
- Skips markets not yet in `finalized` or `settled` status
- For resolved markets:
  1. Extracts `threshold_temp` from the market title using the existing `_extract_threshold` regex pattern (moved from `WeatherStrategy` or duplicated here)
  2. Gets `result` from Kalshi (`yes` / `no`) → `actual_outcome` (1 or 0)
  3. Calls `_fetch_actual_temp(city_name, target_date, dimension)` → float
  4. Computes `brier_score` and `pnl` (existing formulas, unchanged)
  5. Inserts into `position_outcomes` with `actual_temp` populated
  6. Updates `weather_positions.status = 'closed'`
- Calls `_update_calibration_stats()` once after all positions are processed
- Returns list of scored result dicts (same shape as `score_closed_positions`)

**New private method: `_fetch_actual_temp(city_name, target_date, dimension) -> Optional[float]`**

- Looks up city lat/lon from `city_registry.get_city(city_name)`
- Calls Open-Meteo archive API: `https://archive-api.open-meteo.com/v1/archive`
  - `latitude`, `longitude`, `start_date=target_date`, `end_date=target_date`
  - `daily=temperature_2m_max,temperature_2m_min`, `temperature_unit=fahrenheit`
- Returns `temperature_2m_max` for `HIGH` dimension, `temperature_2m_min` for `LOW`
- Returns `None` on error (network failure, unknown city); scoring still proceeds without it

**`_extract_threshold(title) -> Optional[float]`**

- Copied from `WeatherStrategy._extract_threshold` (same regex logic)
- Stored on the `PositionScorer` instance so it doesn't depend on `WeatherStrategy`

**Existing method: `score_closed_positions(target_date)`**

- Kept intact as the targeted per-date path
- Updated internally to also fetch `actual_temp` via `_fetch_actual_temp` (same new helper)
- No signature change — backwards compatible

### `cli.py` — `cmd_score_positions`

- `--date` argument becomes optional (default `None`)
- When no `--date` given: calls `scorer.score_all_open_positions()`
- When `--date` given: calls `scorer.score_closed_positions(target_date)` as before
- Output: prints count of positions scored and a summary per city

Agent invocation: `python cli.py score-positions`

### Database schema

No changes. `position_outcomes.actual_temp` already exists (was always `None`).

The `weather_actuals` table is not written to by the scorer — it remains the domain of `NCEILoader`. The scorer writes `actual_temp` directly to `position_outcomes`.

## Data Flow

```
Agent: python cli.py score-positions
  └─ PositionScorer.score_all_open_positions()
       └─ DB: SELECT * FROM weather_positions WHERE status='open'
       └─ For each open position:
            └─ KalshiClient.get_market(ticker)
                 ├─ Not resolved → skip
                 └─ Resolved (finalized/settled):
                      ├─ _extract_threshold(market title) → threshold_temp
                      ├─ result → actual_outcome (0 or 1)
                      ├─ _fetch_actual_temp(city, date, HIGH|LOW)
                      │    └─ Open-Meteo archive API → actual_temp (°F)
                      ├─ brier_score = (model_prob - actual_outcome)²
                      ├─ pnl = (100 - entry_cents)/100 * qty  [win]
                      │       or  -entry_cents/100 * qty       [loss]
                      ├─ INSERT INTO position_outcomes (... actual_temp ...)
                      └─ UPDATE weather_positions SET status='closed'
       └─ _update_calibration_stats()
```

## Edge Cases

- **Open-Meteo failure**: `actual_temp` stored as `NULL`; Brier score and PnL still computed from the Kalshi binary result. Scoring is not blocked.
- **Unknown city**: `get_city()` raises `KeyError` — caught, `actual_temp` set to `None`, logged as warning.
- **Market not yet resolved**: silently skipped; position remains open for next run.
- **Already scored**: `position_outcomes` has `UNIQUE(market_ticker)` — `INSERT OR IGNORE` prevents double-scoring.
- **Threshold extraction fails**: `actual_temp` is still stored but `threshold_temp` comparison is skipped.

## What Is Not Changing

- PnL formula (unchanged)
- Brier score formula (unchanged)
- `calibration_stats` update logic (unchanged)
- `weather_positions` schema (unchanged)
- `position_outcomes` schema (unchanged)
- Any other jobs (`track.py`, `evaluate.py`, main bot)
