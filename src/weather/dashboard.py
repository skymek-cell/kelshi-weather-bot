"""
Weather Kalshi Trading Bot — KPI Dashboard

Run with: streamlit run src/weather/dashboard.py
Or via:   python cli.py weather-dashboard
"""

import asyncio
import os
from datetime import datetime, timezone, timedelta, date

import aiosqlite
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DB_PATH = os.getenv("DATABASE_URL", "trading_system.db").replace("sqlite:///", "")
REFRESH_INTERVAL = 300  # seconds


def run_async(coro):
    return asyncio.run(coro)


async def fetch_overview(db_path: str) -> dict:
    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        outcomes = await (await db.execute(
            "SELECT SUM(pnl) as total_pnl, COUNT(*) as trades FROM position_outcomes"
        )).fetchone()
        daily = await (await db.execute(
            "SELECT SUM(pnl) as daily_pnl FROM position_outcomes WHERE date=?",
            (date.today().isoformat(),)
        )).fetchone()
        weekly_start = (date.today() - timedelta(days=7)).isoformat()
        weekly = await (await db.execute(
            "SELECT SUM(pnl) as weekly_pnl FROM position_outcomes WHERE date >= ?",
            (weekly_start,)
        )).fetchone()
        open_pos = await (await db.execute(
            "SELECT * FROM weather_positions WHERE status='open' ORDER BY placed_at DESC"
        )).fetchall()
        recent = await (await db.execute(
            "SELECT * FROM position_outcomes ORDER BY scored_at DESC LIMIT 20"
        )).fetchall()
        meta = await (await db.execute(
            "SELECT key, value FROM pipeline_metadata"
        )).fetchall()
    return {
        "total_pnl": outcomes["total_pnl"] or 0.0,
        "daily_pnl": daily["daily_pnl"] or 0.0,
        "weekly_pnl": weekly["weekly_pnl"] or 0.0,
        "total_trades": outcomes["trades"] or 0,
        "open_positions": [dict(r) for r in open_pos],
        "recent_trades": [dict(r) for r in recent],
        "pipeline_meta": {r["key"]: r["value"] for r in meta},
    }


async def fetch_calibration(db_path: str) -> dict:
    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        stats = await (await db.execute(
            """SELECT city, rolling_brier_score, edge_realization_rate, trade_count,
                      active_min_edge, threshold_raised_at
               FROM calibration_stats
               WHERE computed_at = (SELECT MAX(computed_at) FROM calibration_stats cs2 WHERE cs2.city=calibration_stats.city)
               ORDER BY city"""
        )).fetchall()
        outcomes = await (await db.execute(
            "SELECT model_prob, actual_outcome FROM position_outcomes WHERE actual_outcome IS NOT NULL"
        )).fetchall()
    return {
        "stats": [dict(r) for r in stats],
        "outcomes": [dict(r) for r in outcomes],
    }


async def fetch_city_data(db_path: str, city: str) -> dict:
    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        trades = await (await db.execute(
            "SELECT * FROM position_outcomes WHERE city=? ORDER BY date DESC",
            (city,)
        )).fetchall()
        monthly = await (await db.execute(
            "SELECT strftime('%Y-%m', date) as month, SUM(pnl) as pnl, COUNT(*) as trades "
            "FROM position_outcomes WHERE city=? GROUP BY month ORDER BY month",
            (city,)
        )).fetchall()
    return {
        "trades": [dict(r) for r in trades],
        "monthly": [dict(r) for r in monthly],
    }


def pipeline_status_indicator(last_fetch_str: str | None, max_age_hours: float) -> str:
    if not last_fetch_str:
        return "🔴"
    try:
        dt = datetime.fromisoformat(last_fetch_str)
        age_hours = (datetime.now(timezone.utc) - dt).total_seconds() / 3600
        if age_hours < max_age_hours:
            return "🟢"
        elif age_hours < max_age_hours * 2:
            return "🟡"
        else:
            return "🔴"
    except Exception:
        return "🔴"


def render_overview(data: dict):
    st.subheader("Portfolio")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total PnL", f"${data['total_pnl']:.2f}")
    c2.metric("Daily PnL", f"${data['daily_pnl']:.2f}")
    c3.metric("Weekly PnL", f"${data['weekly_pnl']:.2f}")
    c4.metric("Total Trades", data["total_trades"])

    st.subheader("Pipeline Health")
    meta = data["pipeline_meta"]
    nws_indicator = pipeline_status_indicator(meta.get("last_nws_fetch"), max_age_hours=2)
    h1, h2 = st.columns(2)
    h1.markdown(f"{nws_indicator} **NWS Last Fetch:** {meta.get('last_nws_fetch', 'never')[:19]}")
    h2.markdown(f"**Open Positions:** {len(data['open_positions'])}")

    if data["open_positions"]:
        st.subheader("Open Positions")
        df_open = pd.DataFrame(data["open_positions"])
        cols = [c for c in ["city", "direction", "model_prob", "market_prob", "edge", "quantity", "placed_at"] if c in df_open.columns]
        st.dataframe(df_open[cols], use_container_width=True)

    if data["recent_trades"]:
        st.subheader("Recent Trade Feed (last 20)")
        df_recent = pd.DataFrame(data["recent_trades"])
        cols = [c for c in ["city", "direction", "edge", "model_prob", "market_prob", "actual_outcome", "pnl", "brier_score", "scored_at"] if c in df_recent.columns]
        st.dataframe(df_recent[cols], use_container_width=True)


def render_calibration(data: dict):
    stats = data["stats"]
    if not stats:
        st.info("No calibration data yet. Run score-positions after markets close.")
        return

    df_stats = pd.DataFrame(stats)

    st.subheader("Rolling Brier Score by City (lower is better, random=0.25)")
    fig_brier = px.bar(df_stats, x="city", y="rolling_brier_score",
                       color_discrete_sequence=["#636EFA"])
    fig_brier.add_hline(y=0.25, line_dash="dash", line_color="red", annotation_text="Random baseline")
    st.plotly_chart(fig_brier, use_container_width=True)

    st.subheader("Edge Realization Rate by City")
    fig_edge = px.bar(df_stats, x="city", y="edge_realization_rate",
                      color_discrete_sequence=["#00CC96"])
    fig_edge.add_hline(y=0.5, line_dash="dash", line_color="orange", annotation_text="50% baseline")
    st.plotly_chart(fig_edge, use_container_width=True)

    st.subheader("Active Edge Threshold Overrides")
    st.dataframe(df_stats[["city", "active_min_edge", "threshold_raised_at", "trade_count"]], use_container_width=True)

    outcomes = data["outcomes"]
    if len(outcomes) >= 10:
        st.subheader("Calibration Curve (model probability vs. empirical win rate)")
        df_out = pd.DataFrame(outcomes)
        df_out["bucket"] = (df_out["model_prob"] * 10).astype(int) / 10
        cal = df_out.groupby("bucket")["actual_outcome"].mean().reset_index()
        cal.columns = ["model_prob_bucket", "empirical_win_rate"]
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=cal["model_prob_bucket"], y=cal["empirical_win_rate"], mode="lines+markers", name="Model"))
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration", line=dict(dash="dash", color="gray")))
        st.plotly_chart(fig_cal, use_container_width=True)


def render_cities(city: str, data: dict):
    trades = data["trades"]
    monthly = data["monthly"]

    if not trades:
        st.info(f"No trade history for {city} yet.")
        return

    df_t = pd.DataFrame(trades)
    wins = df_t["actual_outcome"].sum()
    total = len(df_t)
    total_pnl = df_t["pnl"].sum()
    avg_edge = df_t["edge"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Win Rate", f"{wins/total*100:.1f}%" if total else "n/a")
    c2.metric("Total PnL", f"${total_pnl:.2f}")
    c3.metric("Avg Edge", f"{avg_edge:.3f}")
    c4.metric("Total Trades", total)

    if monthly:
        df_m = pd.DataFrame(monthly)
        st.subheader("Monthly PnL")
        st.plotly_chart(px.bar(df_m, x="month", y="pnl"), use_container_width=True)

    st.subheader("Trade History")
    cols = [c for c in ["date", "direction", "model_prob", "market_prob", "edge", "actual_outcome", "pnl", "brier_score"] if c in df_t.columns]
    st.dataframe(df_t[cols], use_container_width=True)


def main():
    st.set_page_config(page_title="Weather Kalshi Dashboard", layout="wide")
    st.title("Weather Kalshi Trading Bot — KPI Dashboard")

    tab_overview, tab_calibration, tab_cities = st.tabs(["Overview", "Calibration", "Cities"])

    with tab_overview:
        data = run_async(fetch_overview(DB_PATH))
        render_overview(data)

    with tab_calibration:
        data = run_async(fetch_calibration(DB_PATH))
        render_calibration(data)

    with tab_cities:
        from src.weather.city_registry import CITIES
        city_names = [c.name for c in CITIES]
        selected = st.selectbox("Select City", city_names)
        data = run_async(fetch_city_data(DB_PATH, selected))
        render_cities(selected, data)

    st.markdown("---")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.caption(f"Last rendered: {now_str} · Auto-refresh every {REFRESH_INTERVAL//60} min")
    st.markdown(
        f'<meta http-equiv="refresh" content="{REFRESH_INTERVAL}">',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
