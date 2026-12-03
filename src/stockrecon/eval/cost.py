"""List-price cost estimates. Prices are USD per million tokens (input, output) and can go
stale; they are an estimate for planning, not billing."""

from __future__ import annotations

PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


def estimate_usd(model: str, tokens_in: int, tokens_out: int) -> float | None:
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return tokens_in / 1e6 * price_in + tokens_out / 1e6 * price_out
