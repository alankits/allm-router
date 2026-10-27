"""Deterministic fake adapter: the whole test suite runs offline in seconds."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from router.adapters.base import AdapterError
from router.core import normalize
from router.core.types import AdapterResponse, CanonicalRequest, Chunk


def _request_body(model: str, req: CanonicalRequest) -> dict[str, Any]:
    """Rebuild the OpenAI request the real adapter would send, for fidelity assertions."""
    body = normalize.to_openai(req)
    body["model"] = model
    return body


class FakeAdapter:
    def __init__(
        self,
        text: str = "faked reply",
        n_chunks: int = 3,
        fail_on_model: str | None = None,
        latency_ms: float = 0.0,
    ) -> None:
        self.text = text
        self.n_chunks = n_chunks
        self.fail_on_model = fail_on_model
        self.latency_ms = latency_ms
        self.calls: list[tuple[str, dict[str, Any]]] = []  # (model, forwarded request body)

    async def complete(self, model: str, req: CanonicalRequest) -> AdapterResponse:
        self.calls.append((model, _request_body(model, req)))
        if self.fail_on_model and model == self.fail_on_model:
            raise AdapterError(f"fake failure for {model}", status_code=503, data={"error": "down"})
        assert req.stream is False
        return AdapterResponse(
            status_code=200,
            data={
                "id": "chatcmpl-fake",
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": self.text}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
            usage={"prompt_tokens": 10, "completion_tokens": 5},
        )

    async def stream(self, model: str, req: CanonicalRequest) -> AsyncIterator[Chunk]:
        assert req.stream is True
        if self.fail_on_model and model == self.fail_on_model:
            raise AdapterError(f"fake failure for {model}", status_code=503, data={"error": "down"})
        self.calls.append((model, _request_body(model, req)))
        for i in range(self.n_chunks):
            yield Chunk(
                data={
                    "id": "chatcmpl-fake-stream",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": self.text[i * 3 : (i + 1) * 3] or "x"},
                            "finish_reason": None,
                        }
                    ],
                },
                # providers send the payload itself on the data line; keep it for
                # byte-faithful passthrough of the SSE framing
                line="data: " + json.dumps(
                    {
                        "id": "chatcmpl-fake-stream",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": self.text[i * 3 : (i + 1) * 3] or "x"},
                                "finish_reason": None,
                            }
                        ],
                    }
                ),
            )
        yield Chunk(
            data={
                "id": "chatcmpl-fake-stream",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        )
        yield Chunk(data=None)  # [DONE] terminator
