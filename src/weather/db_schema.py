WEATHER_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS weather_forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    city TEXT NOT NULL,
    target_date TEXT NOT NULL,
    forecast_high REAL,
    forecast_low REAL,
    nbm_spread REAL,
    horizon_hours INTEGER NOT NULL DEFAULT 24,
    fetched_at TEXT NOT NULL,
    UNIQUE(city, target_date, horizon_hours)
);

CREATE TABLE IF NOT EXISTS weather_actuals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    city TEXT NOT NULL,
    date TEXT NOT NULL,
    actual_high REAL,
    actual_low REAL,
    source TEXT NOT NULL DEFAULT 'ghcn',
    UNIQUE(city, date, source)
);

CREATE TABLE IF NOT EXISTS weather_positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    city TEXT NOT NULL,
    target_date TEXT NOT NULL,
    direction TEXT NOT NULL,
    market_ticker TEXT NOT NULL,
    model_prob REAL,
    market_prob REAL,
    edge REAL,
    quantity INTEGER,
    entry_price_cents INTEGER,
    placed_at TEXT,
    live INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'open',
    UNIQUE(market_ticker)
);

CREATE TABLE IF NOT EXISTS position_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    weather_position_id INTEGER REFERENCES weather_positions(id),
    city TEXT NOT NULL,
    date TEXT NOT NULL,
    direction TEXT NOT NULL,
    market_ticker TEXT NOT NULL,
    market_prob REAL,
    model_prob REAL,
    edge REAL,
    actual_temp REAL,
    actual_outcome INTEGER,
    pnl REAL,
    brier_score REAL,
    scored_at TEXT NOT NULL,
    UNIQUE(market_ticker)
);

CREATE TABLE IF NOT EXISTS calibration_stats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    city TEXT NOT NULL,
    computed_at TEXT NOT NULL,
    rolling_brier_score REAL,
    edge_realization_rate REAL,
    trade_count INTEGER,
    active_min_edge REAL NOT NULL DEFAULT 0.08,
    threshold_raised_at TEXT,
    UNIQUE(city, computed_at)
);

CREATE TABLE IF NOT EXISTS pipeline_metadata (
    key TEXT PRIMARY KEY,
    value TEXT,
    updated_at TEXT NOT NULL
);
"""


async def initialize_weather_schema(db_path: str) -> None:
    import aiosqlite
    async with aiosqlite.connect(db_path) as db:
        await db.executescript(WEATHER_SCHEMA_SQL)
        await db.commit()
