"""Sessions: group requests into sessions; remember the current model (PLAN section 5).

Session id comes from a client header when present (Claude Code sends
``x-claude-code-session-id``), else from a hash of the system prompt plus the
first user message — no prompt text is stored, only the hash.
"""

from __future__ import annotations

import hashlib

from router.core.types import CanonicalRequest

SESSION_HEADERS = ("x-claude-code-session-id", "x-router-session-id", "x-session-id")


def resolve_session_id(headers: dict[str, str], req: CanonicalRequest) -> str:
    for name in SESSION_HEADERS:
        value = headers.get(name.lower())
        if value:
            return value
    digest = hashlib.sha256()
    digest.update(req.requested_model.encode())
    for message in req.messages:
        content = getattr(message, "content", None)
        text = content if isinstance(content, str) else ""
        digest.update(f"{message.role}:{text or ''}".encode())
        # hash only what steers session identity; break after the first real user
        if message.role == "user":
            break
    return digest.hexdigest()[:12]


class SessionStore:
    """In-memory sticky-model memory (Phase 1). Cleared on process restart."""

    def __init__(self) -> None:
        self._models: dict[str, str] = {}

    def current(self, session_id: str | None) -> str | None:
        if not session_id:
            return None
        return self._models.get(session_id)

    def remember(self, session_id: str | None, model: str) -> None:
        if session_id and model:
            self._models[session_id] = model
