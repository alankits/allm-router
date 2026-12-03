"""The privacy floor: fail-closed decision, secrets, PII, and path rules (Phase 2).

PLAN section 3 & 9:
- Privacy runs before the policy and can't be overridden. If the privacy floor
  says "local", no later stage can change it.
- Fail closed: if the local model is down, return an error; never fall back to the cloud.
- Incremental scanning: scan only new messages per session, so long contexts stay fast.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from router.config import RouterConfig
from router.core.types import CanonicalRequest, Context, Decision, Message
from router.privacy.detectors import detect_blocked_paths, detect_pii, detect_secrets

PRIVATE_HEADERS = ("x-router-private", "x-private", "x-private-session")


@dataclass
class PrivacyResult:
    hit: bool = False
    reasons: list[str] = field(default_factory=list)


def _message_hash(m: Message) -> str:
    content = m.content
    content_str = content if isinstance(content, str) else str(content)
    raw = f"{m.role}:{content_str}:{m.name}:{m.tool_call_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _raw_payload_text(raw: Any) -> str:
    """Extract scannable text from a preserved image/attachment payload."""
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, dict):
        return str(raw)

    parts: list[str] = []
    for key in ("type", "name", "filename", "url", "media_type", "mime_type", "text", "data"):
        value = raw.get(key)
        if isinstance(value, str):
            parts.append(value)

    image_url = raw.get("image_url")
    if isinstance(image_url, str):
        parts.append(image_url)
    elif isinstance(image_url, dict):
        parts.extend(v for v in image_url.values() if isinstance(v, str))

    source = raw.get("source")
    if isinstance(source, dict):
        parts.extend(v for v in source.values() if isinstance(v, str))

    if not parts:
        try:
            parts.append(json.dumps(raw, default=str))
        except Exception:
            parts.append(str(raw))
    return " ".join(parts)


def _message_text(m: Message) -> str:
    content = m.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if getattr(b, "text", None):
                parts.append(b.text)
            if getattr(b, "name", None):
                parts.append(b.name)
            if getattr(b, "input", None):
                try:
                    parts.append(json.dumps(b.input))
                except Exception:
                    parts.append(str(b.input))
            raw = getattr(b, "raw", None)
            if raw is not None:
                parts.append(_raw_payload_text(raw))
        return " ".join(parts)
    return ""


class PrivacyFloor:
    """Evaluates privacy constraints on a request.

    Features incremental scanning: message hashes that have already been
    scanned in a session are skipped.
    """

    def __init__(self, config: RouterConfig) -> None:
        self.config = config

    def check(
        self,
        req: CanonicalRequest,
        ctx: Context | None = None,
        headers: dict[str, str] | None = None,
        scanned_hashes: set[str] | None = None,
    ) -> tuple[PrivacyResult, set[str]]:
        reasons: list[str] = []
        new_hashes: set[str] = set()

        if not self.config.privacy.enabled:
            return PrivacyResult(hit=False), new_hashes

        # 1. Header check
        if headers:
            for h in PRIVATE_HEADERS:
                val = headers.get(h.lower())
                if val and val.lower() in {"true", "1", "yes", "on"}:
                    reasons.append(f"request header '{h}' marked session private")
                    break

        # 2. Sticky session privacy check
        if ctx and ctx.is_private_session:
            reasons.append("session was previously marked private")

        # 3. Path rules on tool definitions
        if req.tools:
            tools_json = json.dumps(req.tools)
            path_hits = detect_blocked_paths(tools_json, self.config.privacy.blocked_paths)
            reasons.extend(path_hits)

        # 4. Message scanning (incremental)
        blocked_paths = self.config.privacy.blocked_paths
        for msg in req.messages:
            m_hash = _message_hash(msg)
            new_hashes.add(m_hash)
            if scanned_hashes and m_hash in scanned_hashes:
                continue

            text = _message_text(msg)
            if not text:
                continue

            path_hits = detect_blocked_paths(text, blocked_paths)
            if path_hits:
                reasons.extend(path_hits)

            sec_hits = detect_secrets(text)
            if sec_hits:
                reasons.extend(sec_hits)

            pii_hits = detect_pii(text)
            if pii_hits:
                reasons.extend(pii_hits)

        hit = len(reasons) > 0
        return PrivacyResult(hit=hit, reasons=reasons), new_hashes


class PrivacyPolicy:
    """Privacy policy: slots in first in the policy chain (PLAN section 3).

    If the privacy floor triggers, force routing to the configured local tier.
    """

    def __init__(self, config: RouterConfig, floor: PrivacyFloor | None = None) -> None:
        self.config = config
        self.floor = floor or PrivacyFloor(config)

    def decide(self, req: CanonicalRequest, feats: dict[str, Any], ctx: Context) -> Decision | None:
        if not feats.get("privacy_hit"):
            return None

        local_tier = self.config.get_local_tier()
        if feats.get("has_image"):
            vision_tier = self.config.get_vision_tier()
            if vision_tier is not None and vision_tier.provider.lower() in {"ollama", "local"}:
                local_tier = vision_tier
        reasons_list = feats.get("privacy_reasons", [])
        detail = reasons_list[0] if reasons_list else "sensitive content detected"
        reason = (
            f"privacy floor triggered ({detail}); routed to {local_tier.name} to keep sensitive data on-machine"
        )
        return Decision(
            model=local_tier.model,
            tier=local_tier.name,
            source="privacy",
            reason=reason,
            features=dict(feats),
        )
