"""Translation from OpenAI-compatible responses into Anthropic shapes (ADR 0006).

Used when an Anthropic-format request (/v1/messages) is routed to an
OpenAI-compatible backend (PLAN Phase 1, "format translation"). Requests are
translated through the canonical type in `core.normalize`; this module handles
responses and streaming events, including tool_use blocks.
"""

from __future__ import annotations

import json
from typing import Any

_STOP_REASON = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}


def openai_to_anthropic_response(data: dict[str, Any], model: str) -> dict[str, Any]:
    choices = data.get("choices") or [{}]
    choice = choices[0] if choices else {}
    message = choice.get("message") or {}
    content: list[dict[str, Any]] = []
    text = message.get("content")
    if isinstance(text, str) and text:
        content.append({"type": "text", "text": text})
    elif isinstance(text, list):
        for part in text:
            if isinstance(part, dict) and part.get("type") == "text":
                content.append({"type": "text", "text": part.get("text", "")})
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", {})
        content.append(
            {
                "type": "tool_use",
                "id": tc.get("id", "toolu_unknown"),
                "name": fn.get("name", ""),
                "input": _parse_args(fn.get("arguments")),
            }
        )
    if not content:
        content = [{"type": "text", "text": ""}]
    usage = data.get("usage") or {}
    return {
        "id": data.get("id", "msg_proxy"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": _STOP_REASON.get(choice.get("finish_reason"), "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


def anthropic_error(message: str, err_type: str = "api_error") -> dict[str, Any]:
    return {"type": "error", "error": {"type": err_type, "message": message}}


def _sse(event: str, data: dict[str, Any]) -> str:
    return "event: " + event + "\ndata: " + json.dumps(data) + "\n\n"


class AnthropicStreamBuilder:
    """Reframe an OpenAI-compatible SSE stream as Anthropic streaming events.

    Event grammar (strict for Claude Code): message_start, then per block a
    content_block_start, content_block_delta..., content_block_stop, then a
    message_delta with the stop reason, then message_stop.
    """

    def __init__(self, model: str) -> None:
        self.model = model
        self.started = False
        self.next_index = 0
        self.open_text_index: int | None = None
        self.tool_indexes: dict[int, int] = {}  # openai tool index -> anthropic block index
        self.output_tokens = 0

    def _message_start(self) -> str:
        self.started = True
        return _sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_proxy",
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        )

    def _close_text(self) -> list[str]:
        if self.open_text_index is None:
            return []
        out = [_sse("content_block_stop", {"type": "content_block_stop", "index": self.open_text_index})]
        self.open_text_index = None
        return out

    def _text_delta(self, index: int, text: str) -> list[str]:
        out: list[str] = []
        if self.open_text_index is None:
            self.open_text_index = index
            out.append(
                _sse(
                    "content_block_start",
                    {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}},
                )
            )
        out.append(
            _sse(
                "content_block_delta",
                {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text}},
            )
        )
        return out

    def feed(self, chunk: dict[str, Any] | None) -> list[str]:
        if chunk is None:  # [DONE]
            return [*self._close_text(), _sse("message_stop", {"type": "message_stop"})]
        out: list[str] = []
        if not self.started:
            out.append(self._message_start())
            self.started = True
        choices = chunk.get("choices") or [{}]
        choice = choices[0] if choices else {}
        delta = choice.get("delta") or {}

        text = delta.get("content")
        if isinstance(text, str) and text:
            out.extend(self._text_delta(self.next_index, text))

        for tc in delta.get("tool_calls") or []:
            out.extend(self._close_text())
            oi = tc.get("index", 0)
            if oi not in self.tool_indexes:
                block_index = self.next_index
                self.next_index += 1
                self.tool_indexes[oi] = block_index
                fn = tc.get("function", {})
                out.append(
                    _sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {
                                "type": "tool_use",
                                "id": tc.get("id", "toolu_unknown"),
                                "name": fn.get("name", ""),
                                "input": {},
                            },
                        },
                    )
                )
            partial = (tc.get("function", {}) or {}).get("arguments")
            if partial:
                out.append(
                    _sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": self.tool_indexes[oi],
                            "delta": {"type": "input_json_delta", "partial_json": partial},
                        },
                    )
                )

        if chunk.get("usage"):
            self.output_tokens = int((chunk["usage"] or {}).get("completion_tokens") or 0)

        finish = choice.get("finish_reason")
        if finish:
            out.extend(self._close_text())
            for opened in list(self.tool_indexes.items()):
                out.append(_sse("content_block_stop", {"type": "content_block_stop", "index": opened[1]}))
            self.tool_indexes.clear()
            out.append(
                _sse(
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": _STOP_REASON.get(finish, "end_turn"),
                            "stop_sequence": None,
                        },
                        "usage": {"output_tokens": self.output_tokens},
                    },
                )
            )
        if out == [] and not self.started:
            out.append(self._message_start())
        return out
