def kelly_size(
    edge: float,
    payout: float,
    bankroll: float,
    kelly_fraction: float = 0.5,
    max_market_pct: float = 0.05,
    min_order_usd: float = 5.0,
) -> float:
    """
    Fractional Kelly position size.
    Returns 0 if edge <= 0 or resulting size < min_order_usd.
    """
    if edge <= 0:
        return 0.0
    kelly = (edge * (1 + payout)) / payout
    size = min(kelly * kelly_fraction * bankroll, max_market_pct * bankroll)
    return size if size >= min_order_usd else 0.0
