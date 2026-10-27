"""Step features, computed from the request alone, no model calls (Phase 0 subset).

Phase 2 adds session/step features (turn index, tool errors, stalls, code ratio)
in `features/step.py`; rule thresholds keep working unchanged off these keys.
"""

from __future__ import annotations

from typing import Any

from router.core.types import CanonicalRequest

# Rough token estimate; text models average ~4 chars per token.
CHARS_PER_TOKEN = 4


def _message_chars(message: Any) -> int:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(len(getattr(b, "text", "") or "") for b in content)
    return 0


def text_features(req: CanonicalRequest) -> dict[str, Any]:
    prompt_chars = sum(_message_chars(m) for m in req.messages)
    return {
        "prompt_chars": prompt_chars,
        "context_tokens": prompt_chars // CHARS_PER_TOKEN,
        "n_messages": len(req.messages),
        "has_tools": bool(req.tools),
        "n_tools": len(req.tools) if req.tools else 0,
    }
