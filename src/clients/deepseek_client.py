"""
DeepSeek API client — direct access to DeepSeek models without OpenRouter.

Subclasses OpenRouterClient since DeepSeek exposes an OpenAI-compatible API.
Only the base URL, API key, default model, and pricing table differ.

Set LLM_PROVIDER=deepseek in .env to activate.
"""

import os
from typing import Optional

from openai import AsyncOpenAI

from src.clients.openrouter_client import OpenRouterClient

DEEPSEEK_BASE_URL = "https://api.deepseek.com"

DEEPSEEK_MODEL_PRICING = {
    "deepseek-chat": {          # DeepSeek V3 — fast, cheap, good for trading decisions
        "input_per_1k": 0.00027,
        "output_per_1k": 0.00110,
    },
    "deepseek-reasoner": {      # DeepSeek R1 — slower, stronger reasoning
        "input_per_1k": 0.00055,
        "output_per_1k": 0.00219,
    },
}

DEEPSEEK_FALLBACK_ORDER = ["deepseek-chat", "deepseek-reasoner"]


class DeepSeekClient(OpenRouterClient):
    """
    Drop-in replacement for OpenRouterClient that calls DeepSeek's API directly.

    Interface is identical — callers that type-hint against OpenRouterClient
    or XAIClient work unchanged.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: str = "deepseek-chat",
        db_manager=None,
    ):
        resolved_key = api_key or os.getenv("DEEPSEEK_API_KEY", "")

        # Initialise the parent with DeepSeek credentials.
        # We pass the resolved key and override base_url after super().__init__
        # because settings.api.openrouter_base_url would be wrong here.
        super().__init__(
            api_key=resolved_key,
            default_model=default_model,
            db_manager=db_manager,
        )

        # Override base URL and HTTP client to point at DeepSeek
        self.base_url = DEEPSEEK_BASE_URL
        self.client = AsyncOpenAI(
            api_key=resolved_key,
            base_url=DEEPSEEK_BASE_URL,
            timeout=120.0,
            max_retries=0,
        )

        # Override pricing and fallback order
        self.model_costs = {
            m: self.model_costs.get(m) or __import__(
                "src.clients.openrouter_client", fromlist=["ModelCostTracker"]
            ).ModelCostTracker(model=m)
            for m in DEEPSEEK_MODEL_PRICING
        }
        self._deepseek_fallback = DEEPSEEK_FALLBACK_ORDER

        self.usage_file = "logs/daily_deepseek_usage.pkl"
        self.daily_tracker = self._load_daily_tracker()

        self.logger.info(
            "DeepSeek client initialized",
            default_model=self.default_model,
            base_url=DEEPSEEK_BASE_URL,
            available_models=list(DEEPSEEK_MODEL_PRICING.keys()),
        )

    def _calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        pricing = DEEPSEEK_MODEL_PRICING.get(model)
        if pricing is None:
            return (input_tokens + output_tokens) * 0.000001
        return (input_tokens / 1000.0) * pricing["input_per_1k"] + \
               (output_tokens / 1000.0) * pricing["output_per_1k"]

    def _build_fallback_chain(self, requested_model=None):
        first = requested_model or self.default_model
        chain = [first]
        for m in DEEPSEEK_FALLBACK_ORDER:
            if m not in chain:
                chain.append(m)
        return chain
