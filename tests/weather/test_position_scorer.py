import pytest
import asyncio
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
