"""Pytest fixtures shared across the suite."""

from __future__ import annotations

import pytest


# Async tests run under anyio's bundled pytest plugin (ADR 0001: verified here,
# no pytest-asyncio needed). Default backend: asyncio.
@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
