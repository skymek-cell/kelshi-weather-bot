import pytest
from src.weather.edge_calculator import compute_model_prob, compute_edge, TradeSignal

def test_model_prob_yes_above_threshold():
    # forecast=88, rmse=4, threshold=85 → strong YES signal
    prob = compute_model_prob(corrected_forecast=88.0, rmse=4.0, threshold=85.0, direction="YES")
    assert prob > 0.7

def test_model_prob_no_below_threshold():
    # forecast=80, rmse=4, threshold=85 → strong NO signal
    prob = compute_model_prob(corrected_forecast=80.0, rmse=4.0, threshold=85.0, direction="NO")
    assert prob > 0.7

def test_model_prob_at_threshold_is_near_half():
    prob = compute_model_prob(corrected_forecast=85.0, rmse=4.0, threshold=85.0, direction="YES")
    assert 0.45 < prob < 0.55

def test_model_prob_bounds():
    for direction in ("YES", "NO"):
        p = compute_model_prob(70.0, 3.0, 85.0, direction)
        assert 0.0 <= p <= 1.0

def test_compute_edge_positive_when_model_beats_market():
    edge = compute_edge(model_prob=0.72, market_prob=0.40)
    assert edge == pytest.approx(0.32)

def test_compute_edge_negative_when_market_beats_model():
    edge = compute_edge(model_prob=0.30, market_prob=0.60)
    assert edge == pytest.approx(-0.30)

def test_trade_signal_above_threshold():
    signal = TradeSignal.evaluate(
        model_prob=0.75, market_prob=0.40, min_edge=0.08,
        open_interest_usd=1000, market_closes_within_hours=12
    )
    assert signal.should_trade is True
    assert signal.edge == pytest.approx(0.35)

def test_trade_signal_below_threshold():
    signal = TradeSignal.evaluate(
        model_prob=0.45, market_prob=0.40, min_edge=0.08,
        open_interest_usd=1000, market_closes_within_hours=12
    )
    assert signal.should_trade is False

def test_trade_signal_low_liquidity_blocked():
    signal = TradeSignal.evaluate(
        model_prob=0.80, market_prob=0.40, min_edge=0.08,
        open_interest_usd=100, market_closes_within_hours=12
    )
    assert signal.should_trade is False

def test_trade_signal_too_far_out_blocked():
    signal = TradeSignal.evaluate(
        model_prob=0.80, market_prob=0.40, min_edge=0.08,
        open_interest_usd=1000, market_closes_within_hours=36
    )
    assert signal.should_trade is False
