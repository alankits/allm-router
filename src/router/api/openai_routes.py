"""OpenAI-compatible routes: /v1/chat/completions (both modes) and /v1/models.

Bodies stay raw dicts (ADR 0002) so fields agents depend on are never dropped;
forwarding rebuilds them from the canonical request, which round-trips unchanged
by contract test. Every request writes exactly one decision row.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from router.adapters.base import Adapter, AdapterError
from router.adapters.costs import estimate_cost, token_prices
from router.core.normalize import from_openai
from router.core.session import resolve_session_id
from router.core.types import CanonicalRequest, Decision
from router.pipeline import (
    Runtime,
    decision_card,
    openai_error_body,
    usage_from_chunk,
    usage_from_response,
)

router = APIRouter()

SSE_DONE = "data: [DONE]\n\n"


def _headers(decision: Decision) -> dict[str, str]:
    return {"x-router-decision": decision_card(decision)}


def _estimate(rt: Runtime, decision: Decision, usage: dict[str, int] | None) -> float:
    if usage is None:
        return 0.0
    price_in, price_out = token_prices(rt.config.tier(decision.tier))
    return estimate_cost(price_in, price_out, usage["prompt"], usage["completion"])


def _error_response(exc: Exception) -> JSONResponse:
    return JSONResponse(
        openai_error_body(f"invalid request body: {exc}", err_type="invalid_request_error"),
        status_code=400,
    )


@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    rt: Runtime = request.app.state.runtime
    try:
        body: dict[str, Any] = await request.json()
        req = from_openai(body)
    except Exception as exc:  # malformed agent request; answer in the agent's own format
        return _error_response(exc)
    if not req.messages:
        return JSONResponse(
            openai_error_body("messages must not be empty", err_type="invalid_request_error"),
            status_code=400,
        )

    raw_headers = dict(request.headers)
    session_id = resolve_session_id(raw_headers, req)
    try:
        decision, _feats = rt.decide(req, session_id, headers=raw_headers)
    except ValueError as exc:
        return JSONResponse(openai_error_body(str(exc), err_type="service_unavailable"), status_code=503)
    decision_id = rt.store.start_decision(decision, session_id, "openai")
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
        payload = exc.data if "error" in (exc.data or {}) else openai_error_body(str(exc), err_type="api_error")
        return JSONResponse(payload, status_code=status, headers=_headers(decision))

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
    return JSONResponse(resp.data, status_code=resp.status_code, headers=_headers(decision))


async def _stream_events(
    rt: Runtime,
    adapter: Adapter,
    decision: Decision,
    decision_id: int,
    session_id: str | None,
    req: CanonicalRequest,
) -> AsyncIterator[str]:
    """Bridge provider SSE chunks to the client, byte-faithful where available."""
    start = time.perf_counter()
    usage: dict[str, int] | None = None
    error: str | None = None
    try:
        async for chunk in adapter.stream(decision.model, req):
            if chunk.data is not None and chunk.data.get("usage"):
                usage = usage_from_chunk(chunk.data)
            if chunk.line:
                yield chunk.line + "\n\n"
            elif chunk.data is None:
                yield SSE_DONE
            else:
                yield "data: " + json.dumps(chunk.data) + "\n\n"
    except AdapterError as exc:
        error = str(exc)
        yield "data: " + json.dumps(openai_error_body(error, err_type="api_error")) + "\n\n"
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


@router.get("/v1/models")
def list_models(request: Request) -> dict[str, Any]:
    """List the `auto` alias plus each configured model, so agents can select `auto`."""
    rt: Runtime = request.app.state.runtime
    data = [
        {"id": "auto", "object": "model", "created": 0, "owned_by": "allm-router"},
    ]
    for tier in rt.config.tiers.values():
        data.append({"id": tier.model, "object": "model", "created": 0, "owned_by": f"tier:{tier.name}"})
    return {"object": "list", "data": data}
