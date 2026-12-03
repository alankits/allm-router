"""Multimodal guard: image requests must reach a vision-capable tier."""

from __future__ import annotations

from typing import Any

from router.config import RouterConfig, TierConfig
from router.core.types import CanonicalRequest, Context, Decision


class MultimodalPolicy:
    """Route image-bearing requests to a vision tier before sticky/ranker logic."""

    def __init__(self, config: RouterConfig) -> None:
        self.config = config

    def _vision_tier(self) -> TierConfig | None:
        return self.config.get_vision_tier()

    def _is_vision_capable(self, tier: TierConfig, vision_tier: TierConfig | None) -> bool:
        return tier.vision or (vision_tier is not None and tier.name == vision_tier.name)

    def decide(
        self,
        req: CanonicalRequest,
        feats: dict[str, Any],
        ctx: Context,
    ) -> Decision | None:
        if not feats.get("has_image"):
            return None

        requested = req.requested_model
        vision_tier = self._vision_tier()
        is_alias = requested in self.config.aliases or requested == "auto"

        if not is_alias:
            for tier in self.config.tiers.values():
                if requested in {tier.name, tier.model}:
                    if not self._is_vision_capable(tier, vision_tier):
                        raise ValueError(
                            f"request contains an image but pinned model {requested!r} "
                            "does not support image input"
                        )
                    return Decision(
                        model=tier.model,
                        tier=tier.name,
                        source="multimodal",
                        reason=(
                            f"image request pinned to vision-capable {tier.name}; "
                            f"routing there to avoid a multimodal provider error"
                        ),
                        features=dict(feats),
                    )

        if vision_tier is None:
            raise ValueError(
                "request contains an image but no vision-capable tier is configured; "
                "set vision: true on a multimodal model tier"
            )

        return Decision(
            model=vision_tier.model,
            tier=vision_tier.name,
            source="multimodal",
            reason=(
                f"image input detected ({feats.get('n_images', 0)} image part(s)); "
                f"routed to vision-capable tier {vision_tier.name}"
            ),
            features=dict(feats),
        )
