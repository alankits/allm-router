"""Thin OpenAI-compatible adapter (ADR 0003): the only module that touches the HTTP client.

Speaks the OpenAI Chat Completions API against any compatible backend (Ollama's
``/v1`` included). Request bodies are rebuilt from CanonicalRequest, so no fields
the agent sent are dropped (round-trip fidelity is contract-tested in
``tests/unit/test_normalize.py``). httpx sits behind this one file per the ADR.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx

from router.adapters.base import AdapterError
from router.core import normalize
from router.core.types import AdapterResponse, CanonicalRequest, Chunk

DEFAULT_TIMEOUT = 300.0
DONE = "[DONE]"


def build_request_body(model: str, req: CanonicalRequest) -> dict[str, Any]:
    body = normalize.to_openai(req)
    body["model"] = model
    return body


class OpenAICompatAdapter:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        transport: httpx.AsyncTransport | None = None,
    ) -> None:
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers or None,
            timeout=timeout,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self.client.aclose()

    async def complete(self, model: str, req: CanonicalRequest) -> AdapterResponse:
        payload = build_request_body(model, req)
        try:
            resp = await self.client.post("/chat/completions", json=payload)
        except httpx.HTTPError as exc:
            raise AdapterError(f"upstream unavailable: {exc}") from exc
        if resp.status_code >= 400:
            raise AdapterError(
                f"upstream returned {resp.status_code}",
                status_code=resp.status_code,
                data=_safe_json(resp),
            )
        data: dict[str, Any] = _safe_json(resp)
        for choice in data.get("choices", []):
            msg = choice.get("message", {})
            if not msg.get("content") and (msg.get("reasoning") or msg.get("thinking")):
                msg["content"] = msg.get("reasoning") or msg.get("thinking")
        return AdapterResponse(status_code=resp.status_code, data=data, usage=data.get("usage"))

    async def stream(self, model: str, req: CanonicalRequest) -> AsyncIterator[Chunk]:
        payload = build_request_body(model, req)
        try:
            async with self.client.stream("POST", "/chat/completions", json=payload) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise AdapterError(
                        f"upstream returned {resp.status_code}",
                        status_code=resp.status_code,
                        data=_safe_json_bytes(body),
                    )
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload_text = line[len("data:"):].strip()
                    if payload_text == DONE:
                        yield Chunk(data=None, line=line)
                        return
                    chunk_data = _loads(payload_text)
                    for choice in chunk_data.get("choices", []):
                        delta = choice.get("delta", {})
                        if not delta.get("content") and (delta.get("reasoning") or delta.get("thinking")):
                            delta["content"] = delta.get("reasoning") or delta.get("thinking")
                    yield Chunk(data=chunk_data, line=line)
        except httpx.HTTPError as exc:
            raise AdapterError(f"upstream stream failed: {exc}") from exc


def _loads(text: str) -> dict[str, Any]:
    import json

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"_unparsed": text}


def _safe_json(resp: httpx.Response) -> dict[str, Any]:
    try:
        return resp.json()
    except ValueError:
        return {"raw": resp.text}


def _safe_json_bytes(raw: bytes) -> dict[str, Any]:
    import json

    try:
        return json.loads(raw)
    except ValueError:
        return {"raw": raw.decode(errors="replace")}
