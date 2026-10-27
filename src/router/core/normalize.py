"""Normalisation between the two API formats and CanonicalRequest.

One internal request type (PLAN section 3): both formats are converted at the edge
and nothing else in the code knows which API the agent used. Round-trip fidelity
is contract-tested: format -> canonical -> format is unchanged.
"""

from __future__ import annotations

import json
from typing import Any

from router.core.types import Block, CanonicalRequest, Message

# Top-level keys consumed by the canonical fields; anything else is preserved in
# metadata["params"] and echoed back verbatim (tool_choice, stream_options, ...).
_OPENAI_CONSUMED = {"model", "messages", "tools", "stream", "max_tokens", "max_completion_tokens"}
_ANTHROPIC_CONSUMED = {"model", "messages", "tools", "system", "stream", "max_tokens"}


def _apply_content(m: dict[str, Any]) -> str | list[Block] | None:
    content = m.get("content")
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return [_block_from_part(part) for part in content]
    raise ValueError(f"unsupported message content type: {type(content)!r}")


def _block_from_part(part: dict[str, Any]) -> Block:
    ptype = part.get("type")
    if ptype == "text":
        extra = {k: v for k, v in part.items() if k not in {"type", "text"}}
        return Block(type="text", text=part.get("text"), extra=extra)
    if ptype == "tool_use":
        extra = {k: v for k, v in part.items() if k not in {"type", "id", "name", "input"}}
        return Block(
            type="tool_use", id=part.get("id"), name=part.get("name"),
            input=part.get("input"), extra=extra,
        )
    if ptype == "tool_result":
        extra = {k: v for k, v in part.items() if k not in {"type", "tool_use_id", "content"}}
        return _tool_result_block(part.get("tool_use_id"), part.get("content"), extra)
    return Block(type="raw", raw=part)


def _tool_result_block(
    tool_use_id: str | None, content: Any, extra: dict[str, Any] | None = None
) -> Block:
    """Flatten a tool_result: text string or a list of parts becomes plain text."""
    text = ""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(
            part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
        )
    return Block(type="tool_result", tool_use_id=tool_use_id, text=text, extra=extra or {})


def from_openai(body: dict[str, Any]) -> CanonicalRequest:
    messages: list[Message] = []
    for m in body.get("messages", []):
        blocks: list[Block] = []
        content = _apply_content(m)
        if isinstance(content, str):
            blocks = [Block(type="text", text=content)]
        elif isinstance(content, list):
            blocks = content
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            raw_args = fn.get("arguments")
            try:
                args = json.loads(raw_args) if raw_args else {}
            except (TypeError, json.JSONDecodeError):
                args = None
            # keep the original JSON text for byte-faithful round trips
            extra = {"arguments_raw": raw_args} if raw_args is not None else {}
            blocks.append(Block(type="tool_use", id=tc.get("id"), name=fn.get("name"), input=args, extra=extra))
        messages.append(
            Message(
                role=m.get("role", "user"),
                content=_simplify_blocks(blocks),
                name=m.get("name"),
                tool_call_id=m.get("tool_call_id"),
            )
        )
    tools = None
    if body.get("tools"):
        tools = [_tool_from_openai(t) for t in body["tools"]]
    max_tokens = body.get("max_tokens", body.get("max_completion_tokens"))
    return CanonicalRequest(
        messages=messages,
        tools=tools,
        stream=bool(body.get("stream", False)),
        max_tokens=max_tokens,
        session_id=None,
        api_format="openai",
        requested_model=body.get("model", "auto"),
        metadata={"params": {k: v for k, v in body.items() if k not in _OPENAI_CONSUMED}},
    )


def _simplify_blocks(blocks: list[Block]) -> str | list[Block] | None:
    """Keep plain strings plain (round-trip fidelity); structured content stays a list."""
    if not blocks:
        return None
    if len(blocks) == 1 and blocks[0].type == "text" and not blocks[0].extra:
        return blocks[0].text
    return blocks


def _tool_from_openai(tool: dict[str, Any]) -> dict[str, Any]:
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        fn = tool["function"]
        out = {"name": fn.get("name"), "input_schema": fn.get("parameters", {})}
        if fn.get("description"):
            out["description"] = fn["description"]
        return out
    return {"raw": tool}


def _tool_to_openai(tool: dict[str, Any]) -> dict[str, Any]:
    if "raw" in tool and set(tool) == {"raw"}:
        return tool["raw"]
    fn = {"name": tool.get("name"), "parameters": tool.get("input_schema", {})}
    if tool.get("description"):
        fn["description"] = tool["description"]
    return {"type": "function", "function": fn}


def to_openai(req: CanonicalRequest) -> dict[str, Any]:
    out: dict[str, Any] = dict(req.metadata.get("params", {}))
    out["model"] = req.requested_model
    msgs: list[dict[str, Any]] = []
    for m in req.messages:
        msgs.extend(_message_to_openai(m))
    out["messages"] = msgs
    if req.tools:
        out["tools"] = [_tool_to_openai(t) for t in req.tools]
    if req.stream:
        out.setdefault("stream", True)
    else:
        out.pop("stream", None)
        out.pop("stream_options", None)
    if req.max_tokens is not None:
        out["max_tokens"] = req.max_tokens
    return out


def _message_to_openai(m: Message) -> list[dict[str, Any]]:
    """Emit OpenAI message dicts; tool_result blocks become role:"tool" messages."""
    text_parts: list[str] = []
    structured_parts: list[dict[str, Any]] = []
    tool_results: list[Block] = []
    tool_use: list[Block] = []
    blocks: list[Block] = []
    if isinstance(m.content, list):
        blocks = m.content
    elif isinstance(m.content, str):
        text_parts.append(m.content)

    for b in blocks:
        if b.type == "text":
            text_parts.append(b.text or "")
            structured_parts.append({"type": "text", "text": b.text or "", **b.extra})
        elif b.type == "tool_use":
            tool_use.append(b)
        elif b.type == "tool_result":
            tool_results.append(b)
        elif b.type == "raw" and b.raw is not None:
            structured_parts.append(b.raw)

    if m.role == "tool" or tool_results:
        results = tool_results or [
            Block(type="tool_result", tool_use_id=m.tool_call_id, text="\n".join(text_parts))
        ]
        msgs = []
        for r in results:
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": r.tool_use_id or m.tool_call_id,
                    "content": r.text or "",
                }
            )
        if m.role != "tool" and text_parts:
            # text next to tool results (e.g. translated from Anthropic): a user turn
            msgs.append({"role": "user", "content": "\n".join(text_parts)})
        return _with_name(msgs, m)

    message: dict[str, Any] = {"role": m.role}
    if tool_use:
        calls = []
        for b in tool_use:
            args = b.extra.get("arguments_raw")
            if args is None:
                obj = b.input if b.input is not None else {}
                args = json.dumps(obj, separators=(",", ":"))
            calls.append({"id": b.id, "type": "function", "function": {"name": b.name, "arguments": args}})
        message["tool_calls"] = calls
        message["content"] = "\n".join(text_parts) if text_parts else None
    elif structured_parts:
        message["content"] = [
            p for p in structured_parts
            if p.get("type") == "text" and p.get("text", "") or p.get("type") != "text"
        ]
        # preserve original order (text parts already appended first above)
    elif text_parts:
        message["content"] = "\n".join(text_parts)
    else:
        message["content"] = None
    if m.name:
        message["name"] = m.name
    if m.tool_call_id and not tool_results:
        message["tool_call_id"] = m.tool_call_id
    return [message]


def _with_name(msgs: list[dict[str, Any]], m: Message) -> list[dict[str, Any]]:
    if m.name and msgs:
        msgs[0]["name"] = m.name
    return msgs
