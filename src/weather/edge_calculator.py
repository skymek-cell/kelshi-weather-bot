from dataclasses import dataclass
from scipy.stats import norm

MIN_LIQUIDITY_USD = 500
MAX_HOURS_TO_CLOSE = 48
MAX_EDGE = 0.35          # edges above this are almost certainly model error, not real alpha
MIN_MARKET_PROB = 0.08   # don't bet YES against a market priced below 8¢ unless model is very sure
MIN_MODEL_PROB_FOR_THIN_MARKET = 0.60  # model confidence required when market_prob < MIN_MARKET_PROB


def compute_model_prob(corrected_forecast: float, rmse: float, threshold: float, direction: str) -> float:
    """P(actual > threshold | corrected_forecast, rmse) for YES; 1 - that for NO."""
    p_yes = 1.0 - norm.cdf(threshold, loc=corrected_forecast, scale=rmse)
    return p_yes if direction == "YES" else 1.0 - p_yes


def compute_edge(model_prob: float, market_prob: float) -> float:
    return model_prob - market_prob


@dataclass
class TradeSignal:
    should_trade: bool
    edge: float
    model_prob: float
    market_prob: float
    reason: str = ""

    @classmethod
    def evaluate(
        cls,
        model_prob: float,
        market_prob: float,
        min_edge: float,
        open_interest_usd: float,
        market_closes_within_hours: float,
    ) -> "TradeSignal":
        edge = compute_edge(model_prob, market_prob)
        if open_interest_usd < MIN_LIQUIDITY_USD:
            return cls(False, edge, model_prob, market_prob, "insufficient_liquidity")
        if market_closes_within_hours > MAX_HOURS_TO_CLOSE:
            return cls(False, edge, model_prob, market_prob, "too_far_out")
        if edge < min_edge:
            return cls(False, edge, model_prob, market_prob, "edge_below_threshold")
        if edge > MAX_EDGE:
            return cls(False, edge, model_prob, market_prob, "edge_implausibly_large")
        if market_prob < MIN_MARKET_PROB and model_prob < MIN_MODEL_PROB_FOR_THIN_MARKET:
            return cls(False, edge, model_prob, market_prob, "market_too_one_sided")
        return cls(True, edge, model_prob, market_prob, "signal_ok")
