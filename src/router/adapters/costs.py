"""Cost accounting: tokens -> estimated cost from the config price table.

Prices are per million tokens. Local tiers price at 0, so estimates stay 0
unless a hosted tier is configured. Costs from price tables are estimates,
never bills (PLAN section 15 wording rules).
"""

from __future__ import annotations

from typing import Any


def token_prices(tier_cfg: Any) -> tuple[float, float]:
    """(input, output) prices per million tokens, in whatever currency the config uses."""

    def _price(field_name: str) -> float:
        if isinstance(tier_cfg, dict):
            value = tier_cfg.get(field_name, 0.0)
        else:
            value = getattr(tier_cfg, field_name, 0.0)
        return float(value or 0.0)

    return (_price("input_price_per_mtok"), _price("output_price_per_mtok"))


def estimate_cost(
    price_in_per_mtok: float,
    price_out_per_mtok: float,
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> float:
    if prompt_tokens is None or completion_tokens is None:
        return 0.0
    return (prompt_tokens * price_in_per_mtok + completion_tokens * price_out_per_mtok) / 1_000_000
