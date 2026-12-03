"""Anthropic-compatible routes: POST /v1/messages (+ optional count_tokens).

Requests arrive in Anthropic format, are canonicalised like every other request,
routed by the policy chain, and — when the chosen backend is OpenAI-compatible —
translated on the way in (via `core.normalize`) and on the way out (via
`core.translate`). Streaming reframes provider SSE into the strict Anthropic
event grammar (message_start → content blocks → message_delta → message_stop).
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from router.adapters.base import Adapter, AdapterError
from router.adapters.costs import estimate_cost, token_prices
from router.core.normalize import from_anthropic
from router.core.session import resolve_session_id
from router.core.translate import (
    AnthropicStreamBuilder,
    anthropic_error,
    openai_to_anthropic_response,
)
from router.pipeline import Runtime, decision_card, usage_from_chunk, usage_from_response

router = APIRouter()


def _headers(decision: Any) -> dict[str, str]:
    return {"x-router-decision": decision_card(decision)}


def _estimate(rt: Runtime, decision: Any, usage: dict[str, int] | None) -> float:
    if usage is None:
        return 0.0
    price_in, price_out = token_prices(rt.config.tier(decision.tier))
    return estimate_cost(price_in, price_out, usage["prompt"], usage["completion"])


@router.post("/v1/messages")
async def messages(request: Request):
    rt: Runtime = request.app.state.runtime
    try:
        body: dict[str, Any] = await request.json()
        req = from_anthropic(body)
    except Exception as exc:
        return JSONResponse(anthropic_error(f"invalid request body: {exc}", "invalid_request_error"), status_code=400)
    if not req.messages:
        return JSONResponse(anthropic_error("messages must not be empty", "invalid_request_error"), status_code=400)

    raw_headers = dict(request.headers)
    session_id = resolve_session_id(raw_headers, req)
    try:
        decision, _feats = rt.decide(req, session_id, headers=raw_headers)
    except ValueError as exc:
        return JSONResponse({"type": "error", "error": {"type": "overloaded_error", "message": str(exc)}}, status_code=503)
    decision_id = rt.store.start_decision(decision, session_id, "anthropic")
    adapter = rt.adapter_for(decision)

    if req.stream:
        return StreamingResponse(
            _stream_events(rt, adapter, decision, decision_id, session_id, req),
            media_type="text/event-stream",
            headers=_headers(decision),
        )

    start = time.perf_counter()
    try:
        resp = await adapter.complete(decision.model, req)
    except AdapterError as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        rt.store.finish_decision(decision_id, None, None, 0.0, latency_ms, error=str(exc))
        rt.remember_choice(session_id, decision)
        status = exc.status_code or 502
        message = (exc.data or {}).get("error", {}).get("message") if isinstance((exc.data or {}).get("error"), dict) else str(exc)
        err_type = "overloaded_error" if status == 529 else "api_error"
        return JSONResponse(anthropic_error(str(message), err_type), status_code=status, headers=_headers(decision))

    latency_ms = (time.perf_counter() - start) * 1000
    usage = usage_from_response(resp)
    cost = _estimate(rt, decision, usage)
    rt.store.finish_decision(
        decision_id,
        usage["prompt"] if usage else None,
        usage["completion"] if usage else None,
        cost,
        latency_ms,
    )
    rt.remember_choice(session_id, decision)
    payload = openai_to_anthropic_response(resp.data, model=decision.model)
    return JSONResponse(payload, status_code=resp.status_code, headers=_headers(decision))


async def _stream_events(
    rt: Runtime,
    adapter: Adapter,
    decision: Any,
    decision_id: int,
    session_id: str | None,
    req: Any,
) -> AsyncIterator[str]:
    start = time.perf_counter()
    usage: dict[str, int] | None = None
    error: str | None = None
    builder = AnthropicStreamBuilder(model=decision.model)
    try:
        async for chunk in adapter.stream(decision.model, req):
            if chunk.data is not None and chunk.data.get("usage"):
                usage = usage_from_chunk(chunk.data)
            for piece in builder.feed(chunk.data):
                yield piece
    except AdapterError as exc:
        error = str(exc)
        builder.feed(None)  # ensure the stream grammar still closes politely
        yield anthropic_error_sse(error)
    finally:
        latency_ms = (time.perf_counter() - start) * 1000
        cost = _estimate(rt, decision, usage)
        rt.store.finish_decision(
            decision_id,
            usage["prompt"] if usage else None,
            usage["completion"] if usage else None,
            cost,
            latency_ms,
            error,
        )
        rt.remember_choice(session_id, decision)


def anthropic_error_sse(message: str) -> str:
    """Close an interrupted stream with an Anthropic-format error event."""
    from router.core.translate import _sse

    return _sse("error", anthropic_error(message))


@router.post("/v1/messages/count_tokens")
async def count_tokens(request: Request) -> dict[str, int]:
    """Coarse estimate (≈4 chars/token) so Claude Code's count isn't a hard error."""
    try:
        body = await request.json()
        req = from_anthropic(body)
    except Exception:
        return {"input_tokens": 0}
    chars = 0
    for m in req.messages:
        if isinstance(m.content, str):
            chars += len(m.content)
        elif isinstance(m.content, list):
            chars += sum(len(b.text or "") for b in m.content)
    return {"input_tokens": chars // 4}
