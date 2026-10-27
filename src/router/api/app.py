"""FastAPI app factory (ADR 0002: FastAPI used thinly, raw dict bodies kept)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from router.api import anthropic_routes, openai_routes
from router.pipeline import Runtime
from router.store.sqlite import DecisionStore


def create_app(config_path: str = "config.yaml", runtime: Runtime | None = None) -> FastAPI:
    """Build the proxy app.

    In production: `create_app("config.yaml")` loads the YAML config, the SQLite
    store and the rule chain. In tests: pass a pre-built `Runtime` with fake
    adapters (ADR 0002: dependency injection keeps tests offline).
    """
    if runtime is None:
        from router.config import load_config
        from router.policy.fallback import FallbackPolicy
        from router.policy.rules import RulesPolicy
        from router.policy.sticky import StickyPolicy

        config = load_config(config_path)
        store = DecisionStore(config.log.db_path)
        runtime = Runtime(config, store, [StickyPolicy(config), RulesPolicy(config), FallbackPolicy(config)])

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            # Runtime.aclose closes adapters that own HTTP clients and then the store;
            # it skips anything without an aclose (like the FakeAdapter in tests).
            await runtime.aclose()

    app = FastAPI(title="allm-router", version="0.1.0", lifespan=lifespan)
    app.state.runtime = runtime
    app.include_router(openai_routes.router)
    app.include_router(anthropic_routes.router)
    return app
