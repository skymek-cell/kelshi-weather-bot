import pytest
from src.weather.kelly_sizer import kelly_size

def test_positive_edge_returns_positive_size():
    size = kelly_size(edge=0.20, payout=1.0, bankroll=1000.0)
    assert size > 0

def test_zero_edge_returns_zero():
    assert kelly_size(edge=0.0, payout=1.0, bankroll=1000.0) == 0.0

def test_negative_edge_returns_zero():
    assert kelly_size(edge=-0.10, payout=1.0, bankroll=1000.0) == 0.0

def test_caps_at_max_market_pct():
    # Very large edge should still be capped
    size = kelly_size(edge=0.90, payout=1.0, bankroll=1000.0, max_market_pct=0.05)
    assert size <= 50.0

def test_below_min_order_returns_zero():
    # Tiny bankroll → Kelly amount below min_order
    size = kelly_size(edge=0.10, payout=1.0, bankroll=10.0, min_order_usd=5.0)
    assert size == 0.0

def test_half_kelly_applied():
    # kelly_fraction = edge * (1 + payout) / payout = 0.20 * 2 = 0.40
    # half_kelly = 0.40 * 0.5 = 0.20
    # size = min(0.20 * 1000, 0.05 * 1000) = min(200, 50) = 50
    size = kelly_size(edge=0.20, payout=1.0, bankroll=1000.0, kelly_fraction=0.5, max_market_pct=0.05)
    assert size == pytest.approx(50.0)
