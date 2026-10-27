"""YAML + env configuration loading, with the price table for cost accounting.

Real API keys live only in `.env` (never committed); a tier references its key
by env-var *name* (`api_key_env`), resolved at adapter construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass
class LogConfig:
    db_path: str = "router.db"
    log_content: bool = False


@dataclass
class TierConfig:
    name: str
    provider: str
    model: str
    base_url: str
    api_key_env: str | None = None
    input_price_per_mtok: float = 0.0
    output_price_per_mtok: float = 0.0


@dataclass
class RoutingConfig:
    default_tier: str
    tools_tier: str | None = None
    long_context_tier: str | None = None
    long_context_tokens: int = 6000
    escalation_tokens: int = 20000


@dataclass
class RouterConfig:
    server: ServerConfig
    log: LogConfig
    tiers: dict[str, TierConfig]  # insertion order = config order
    routing: RoutingConfig
    aliases: dict[str, str | None]
    path: str = ""

    def tier(self, name: str) -> TierConfig:
        return self.tiers[name]

    @property
    def default_tier(self) -> TierConfig:
        return self.tiers[self.routing.default_tier]

    def resolve_model_alias(self, requested_model: str) -> str | None:
        """`auto` (or another alias) -> concrete model; a configured model passes through."""
        if requested_model in self.aliases:
            tier_name = self.aliases[requested_model] or self.routing.default_tier
            return self.tiers[tier_name].model
        for tier in self.tiers.values():
            if requested_model in {tier.model, tier.name}:
                return tier.model
        return None


def load_config(path: str | Path) -> RouterConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
    tiers = {
        name: TierConfig(
            name=name,
            provider=spec.get("provider", "openai-compatible"),
            model=spec["model"],
            base_url=spec["base_url"],
            api_key_env=spec.get("api_key_env"),
            input_price_per_mtok=float(spec.get("input_price_per_mtok", 0.0) or 0.0),
            output_price_per_mtok=float(spec.get("output_price_per_mtok", 0.0) or 0.0),
        )
        for name, spec in raw.get("tiers", {}).items()
    }
    if not tiers:
        raise ValueError("config must define at least one tier")
    routing_raw = raw.get("routing", {})
    routing = RoutingConfig(
        default_tier=routing_raw.get("default_tier") or next(iter(tiers)),
        tools_tier=routing_raw.get("tools_tier"),
        long_context_tier=routing_raw.get("long_context_tier"),
        long_context_tokens=int(routing_raw.get("long_context_tokens", 6000)),
        escalation_tokens=int(routing_raw.get("escalation_tokens", 20000)),
    )
    return RouterConfig(
        server=ServerConfig(**(raw.get("server") or {})),
        log=LogConfig(**(raw.get("log") or {})),
        tiers=tiers,
        routing=routing,
        aliases=raw.get("aliases", {"auto": None}) or {},
        path=str(path),
    )
