"""Cost accounting: tokens -> estimated cost from the config price table.

Prices are per million tokens. Local tiers price at 0, so estimates stay 0
unless a hosted tier is configured. Costs from price tables are estimates,
never bills (PLAN section 15 wording rules).
"""

from __future__ import annotations

from typing import Any


def token_prices(tier_cfg: dict[str, Any]) -> tuple[float, float]:
    """(input, output) prices per million tokens, in whatever currency the config uses."""
    return (
        float(tier_cfg.get("input_price_per_mtok", 0.0) or 0.0),
        float(tier_cfg.get("output_price_per_mtok", 0.0) or 0.0),
    )


def estimate_cost(
    price_in_per_mtok: float,
    price_out_per_mtok: float,
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> float:
    if prompt_tokens is None or completion_tokens is None:
        return 0.0
    return (prompt_tokens * price_in_per_mtok + completion_tokens * price_out_per_mtok) / 1_000_000
