import pytest
import asyncio
import tempfile
import os
from datetime import date, datetime, timezone
from src.weather.position_scorer import PositionScorer, brier_score


def test_brier_score_perfect_yes():
    assert brier_score(model_prob=1.0, actual_outcome=1) == pytest.approx(0.0)


def test_brier_score_perfect_no():
    assert brier_score(model_prob=0.0, actual_outcome=0) == pytest.approx(0.0)


def test_brier_score_random():
    # model_prob=0.5, either outcome → brier = 0.25
    assert brier_score(0.5, 1) == pytest.approx(0.25)
    assert brier_score(0.5, 0) == pytest.approx(0.25)


def test_brier_score_wrong_prediction():
    # model says 80% YES, actual is NO → high score (bad)
    assert brier_score(0.8, 0) == pytest.approx(0.64)


@pytest.mark.asyncio
async def test_adapt_thresholds_raises_when_brier_bad():
    scorer = PositionScorer(db_path=":memory:", kalshi_client=None)
    # Seed calibration data with poor Brier score for NYC
    stats = {"New York": {"rolling_brier": 0.25, "weeks_above_threshold": 2, "current_min_edge": 0.08}}
    result = scorer._compute_threshold_adjustments(stats, brier_threshold=0.20, step=0.03)
    assert result["New York"] == pytest.approx(0.11)


@pytest.mark.asyncio
async def test_adapt_thresholds_no_change_when_ok():
    scorer = PositionScorer(db_path=":memory:", kalshi_client=None)
    stats = {"New York": {"rolling_brier": 0.15, "weeks_above_threshold": 0, "current_min_edge": 0.08}}
    result = scorer._compute_threshold_adjustments(stats, brier_threshold=0.20, step=0.03)
    assert result["New York"] == pytest.approx(0.08)


@pytest.mark.asyncio
async def test_score_outcome_computes_correct_brier():
    outcome = {
        "model_prob": 0.75,
        "actual_outcome": 0,
    }
    score = brier_score(outcome["model_prob"], outcome["actual_outcome"])
    assert score == pytest.approx((0.75 - 0) ** 2)


@pytest.mark.asyncio
async def test_adapt_thresholds_raises_after_two_bad_weeks():
    """Integration test: adapt_thresholds actually raises min_edge after 2+ consecutive bad weeks."""
    import aiosqlite
    from src.weather.db_schema import initialize_weather_schema

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        await initialize_weather_schema(db_path)
        # Seed 3 consecutive weeks of bad Brier scores for "New York"
        async with aiosqlite.connect(db_path) as db:
            for i, ts in enumerate(["2026-04-26T00:00:00+00:00", "2026-05-03T00:00:00+00:00", "2026-05-10T00:00:00+00:00"]):
                await db.execute(
                    "INSERT INTO calibration_stats (city, computed_at, rolling_brier_score, edge_realization_rate, trade_count, active_min_edge) VALUES (?,?,?,?,?,?)",
                    ("New York", ts, 0.25, 0.4, 10, 0.08)
                )
            await db.commit()

        scorer = PositionScorer(db_path=db_path, kalshi_client=None)
        changes = await scorer.adapt_thresholds()
        assert changes["New York"] == pytest.approx(0.11), f"Expected 0.11, got {changes['New York']}"
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_adapt_thresholds_no_raise_after_one_bad_week():
    """Integration test: adapt_thresholds does NOT raise after only 1 bad week."""
    import aiosqlite
    from src.weather.db_schema import initialize_weather_schema

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        await initialize_weather_schema(db_path)
        async with aiosqlite.connect(db_path) as db:
            # 1 bad week, 1 good week before it
            await db.execute(
                "INSERT INTO calibration_stats (city, computed_at, rolling_brier_score, edge_realization_rate, trade_count, active_min_edge) VALUES (?,?,?,?,?,?)",
                ("New York", "2026-05-03T00:00:00+00:00", 0.15, 0.6, 10, 0.08)
            )
            await db.execute(
                "INSERT INTO calibration_stats (city, computed_at, rolling_brier_score, edge_realization_rate, trade_count, active_min_edge) VALUES (?,?,?,?,?,?)",
                ("New York", "2026-05-10T00:00:00+00:00", 0.25, 0.4, 10, 0.08)
            )
            await db.commit()

        scorer = PositionScorer(db_path=db_path, kalshi_client=None)
        changes = await scorer.adapt_thresholds()
        assert changes["New York"] == pytest.approx(0.08), f"Expected 0.08, got {changes['New York']}"
    finally:
        os.unlink(db_path)
