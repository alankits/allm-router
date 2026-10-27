"""Adapter protocol and shared adapter errors (ADR 0003).

The HTTP client is hidden behind this protocol, so swapping it is a one-file
change. Implementations live next door: ``fake.py`` for tests, ``openai_compat.py``
for real OpenAI-compatible backends (Ollama included).
"""

from __future__ import annotations

from router.core.types import Adapter as Adapter  # re-export for convenience

__all__ = ["Adapter", "AdapterError"]


class AdapterError(Exception):
    """A provider call failed (network, timeout, or a non-2xx response body)."""

    def __init__(self, message: str, status_code: int | None = None, data: dict | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.data = data if data is not None else {}
