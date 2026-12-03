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
    """In-memory sticky-model and session state memory (Phase 1/2). Cleared on process restart."""

    def __init__(self) -> None:
        self._models: dict[str, str] = {}
        self._step_indices: dict[str, int] = {}
        self._requests_since_switch: dict[str, int] = {}
        self._private_sessions: set[str] = set()
        self._scanned_hashes: dict[str, set[str]] = {}

    def current(self, session_id: str | None) -> str | None:
        if not session_id:
            return None
        return self._models.get(session_id)

    def step_index(self, session_id: str | None) -> int:
        if not session_id:
            return 0
        return self._step_indices.get(session_id, 0)

    def advance_step(self, session_id: str | None) -> int:
        if not session_id:
            return 0
        curr = self._step_indices.get(session_id, 0)
        self._step_indices[session_id] = curr + 1
        return curr

    def requests_since_switch(self, session_id: str | None) -> int:
        if not session_id:
            return 0
        return self._requests_since_switch.get(session_id, 0)

    def is_private(self, session_id: str | None) -> bool:
        if not session_id:
            return False
        return session_id in self._private_sessions

    def mark_private(self, session_id: str | None) -> None:
        if session_id:
            self._private_sessions.add(session_id)

    def scanned_hashes(self, session_id: str | None) -> set[str]:
        if not session_id:
            return set()
        return self._scanned_hashes.setdefault(session_id, set())

    def add_scanned_hashes(self, session_id: str | None, hashes: set[str]) -> None:
        if session_id and hashes:
            self._scanned_hashes.setdefault(session_id, set()).update(hashes)

    def remember(self, session_id: str | None, model: str) -> None:
        if not session_id or not model:
            return
        prev_model = self._models.get(session_id)
        if prev_model != model:
            self._models[session_id] = model
            self._requests_since_switch[session_id] = 0
        else:
            self._requests_since_switch[session_id] = self._requests_since_switch.get(session_id, 0) + 1
