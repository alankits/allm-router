"""YAML + env configuration loading, with the price table for cost accounting.

Real API keys live only in `.env` (never committed); a tier references its key
by env-var *name* (`api_key_env`), resolved at adapter construction.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    api_key_env: str | None = None


@dataclass
class LogConfig:
    db_path: str = "router.db"
    log_content: bool = False


@dataclass
class RankerConfig:
    """Trained OfflineEval ranker (Phase 3) wired into the policy chain.

    The model predicts, for each benchmark tier 0-3, the probability that the
    tier is *sufficient* for the step. The decision rule picks the cheapest
    tier whose sufficiency probability clears `threshold` (τ): τ is the
    user's quality-versus-cost dial (PLAN section 10).
    """

    enabled: bool = False
    model_path: str | None = None  # trained artifact; None or missing = skip
    threshold: float = 0.7  # τ: cheapest tier with P(sufficient) >= τ
    # benchmark tier index -> config tier name the chain may route to
    tier_map: dict[int, str] = field(default_factory=dict)


@dataclass
class BanditConfig:
    """Outcome-based learning bandit policy (Phase 4, PLAN section 11).

    LinUCB or Thompson Sampling over tiers, initialized/prior-guided by the ranker.
    Runs in shadow mode by default (release default): the bandit records what it
    would choose, but the ranker/chain decides what serves the request.
    """

    enabled: bool = False
    shadow: bool = True  # Release default: records choice next to ranker, never alters served model
    algorithm: str = "linucb"  # "linucb" | "thompson"
    alpha: float = 0.5  # exploration parameter (UCB width / posterior variance scale)
    exploration_rate: float = 0.05  # capped exploration rate (max 5% down-exploration)
    lambda_cost: float = 0.15  # λ in reward: success - λ * cost
    model_path: str | None = None  # optional path to save/load learned bandit parameters


@dataclass
class LayaConfig:
    """Laya semantic prompt complexity classifier (Phase 6)."""

    enabled: bool = False
    model_name: str = "convaiinnovations/laya-typed-decisions"
    device: str = "cuda"
    mapping: dict[str, str] = field(default_factory=lambda: {
        "SIMPLE": "local-tiny",
        "MEDIUM": "local-small",
        "COMPLEX": "local-large",
    })


@dataclass
class TierConfig:
    name: str
    provider: str
    model: str
    base_url: str
    api_key_env: str | None = None
    input_price_per_mtok: float = 0.0
    output_price_per_mtok: float = 0.0
    vision: bool = False


@dataclass
class RoutingConfig:
    default_tier: str
    tools_tier: str | None = None
    long_context_tier: str | None = None
    long_context_tokens: int = 6000
    escalation_tokens: int = 20000


@dataclass
class PrivacyConfig:
    enabled: bool = True
    blocked_paths: list[str] = field(default_factory=lambda: ["secrets/**", "*.pem", "*.key", ".env*", "*id_rsa*"])
    local_tier: str | None = None


@dataclass
class RouterConfig:
    server: ServerConfig
    log: LogConfig
    tiers: dict[str, TierConfig]  # insertion order = config order
    routing: RoutingConfig
    aliases: dict[str, str | None]
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    ranker: RankerConfig = field(default_factory=RankerConfig)
    bandit: BanditConfig = field(default_factory=BanditConfig)
    laya: LayaConfig = field(default_factory=LayaConfig)
    path: str = ""

    def tier(self, name: str) -> TierConfig:
        return self.tiers[name]

    @property
    def default_tier(self) -> TierConfig:
        return self.tiers[self.routing.default_tier]

    def get_local_tier(self) -> TierConfig:
        """Find the local tier for privacy-sensitive requests."""
        if self.privacy.local_tier and self.privacy.local_tier in self.tiers:
            tier = self.tiers[self.privacy.local_tier]
            if tier.provider.lower() in {"ollama", "local"}:
                return tier
            raise ValueError(f"privacy.local_tier {tier.name!r} is not a local provider")
        for tier in self.tiers.values():
            if tier.provider.lower() in {"ollama", "local"}:
                return tier
        raise ValueError("privacy is enabled but no local provider tier is configured")

    def get_vision_tier(self) -> TierConfig | None:
        """Find an explicitly vision-capable tier, with a model-name fallback."""
        for tier in self.tiers.values():
            if tier.vision:
                return tier
        for tier in self.tiers.values():
            model = tier.model.lower()
            if "vl" in model or "vision" in model:
                return tier
        return None

    def resolve_model_alias(self, requested_model: str) -> str | None:
        """`auto` (or another alias) -> concrete model; a configured model passes through."""
        if requested_model in self.aliases:
            tier_name = self.aliases[requested_model] or self.routing.default_tier
            return self.tiers[tier_name].model
        for tier in self.tiers.values():
            if requested_model in {tier.model, tier.name}:
                return tier.model
        return None

    def tiers_in_order(self, names: list[str]) -> list[TierConfig]:
        """Config tiers, ordered for the ranker: cheapest valuable option first."""
        return [self.tiers[n] for n in names]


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
            vision=bool(spec.get("vision", False)),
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
    privacy_raw = raw.get("privacy", {})
    privacy = PrivacyConfig(
        enabled=bool(privacy_raw.get("enabled", True)),
        blocked_paths=list(privacy_raw.get("blocked_paths", ["secrets/**", "*.pem", "*.key", ".env*", "*id_rsa*"])),
        local_tier=privacy_raw.get("local_tier"),
    )
    ranker_raw = raw.get("ranker", {})
    tier_map = {int(k): str(v) for k, v in (ranker_raw.get("tier_map") or {}).items()}
    ranker = RankerConfig(
        enabled=bool(ranker_raw.get("enabled", False)),
        model_path=ranker_raw.get("model_path"),
        threshold=float(ranker_raw.get("threshold", 0.7)),
        tier_map=tier_map,
    )
    bandit_raw = raw.get("bandit", {})
    bandit = BanditConfig(
        enabled=bool(bandit_raw.get("enabled", False)),
        shadow=bool(bandit_raw.get("shadow", True)),
        algorithm=str(bandit_raw.get("algorithm", "linucb")),
        alpha=float(bandit_raw.get("alpha", 0.5)),
        exploration_rate=float(bandit_raw.get("exploration_rate", 0.05)),
        lambda_cost=float(bandit_raw.get("lambda_cost", 0.15)),
        model_path=bandit_raw.get("model_path"),
    )
    laya_raw = raw.get("laya", {})
    laya_mapping = dict(laya_raw.get("mapping") or {
        "SIMPLE": "local-tiny",
        "MEDIUM": "local-small",
        "COMPLEX": "local-large",
    })
    laya = LayaConfig(
        enabled=bool(laya_raw.get("enabled", False)),
        model_name=str(laya_raw.get("model_name", "convaiinnovations/laya-typed-decisions")),
        device=str(laya_raw.get("device", "cuda")),
        mapping=laya_mapping,
    )
    server = ServerConfig(**(raw.get("server") or {}))
    if os.environ.get("ROUTER_HOST"):
        server.host = os.environ["ROUTER_HOST"]
    if os.environ.get("ROUTER_PORT"):
        server.port = int(os.environ["ROUTER_PORT"])

    log_cfg = LogConfig(**(raw.get("log") or {}))
    if os.environ.get("ROUTER_DB_PATH"):
        log_cfg.db_path = os.environ["ROUTER_DB_PATH"]

    if os.environ.get("ROUTER_RANKER_THRESHOLD"):
        ranker.threshold = float(os.environ["ROUTER_RANKER_THRESHOLD"])

    return RouterConfig(
        server=server,
        log=log_cfg,
        tiers=tiers,
        routing=routing,
        aliases=raw.get("aliases", {"auto": None}) or {},
        privacy=privacy,
        ranker=ranker,
        bandit=bandit,
        laya=laya,
        path=str(path),
    )
