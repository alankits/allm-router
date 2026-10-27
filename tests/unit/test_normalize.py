"""Round-trip and shape tests for the canonical request types and OpenAI normalisation.

The plan's Phase 0 acceptance test: normalising an OpenAI request and back gives
the same JSON (test_openai_roundtrip_*). Anthropic round trips land in Phase 1.
"""

import json

from router.core import normalize as nz
from router.core.types import CanonicalRequest


def test_openai_roundtrip_basic() -> None:
    body = {
        "model": "auto",
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Fix the failing test."},
        ],
        "temperature": 0.2,
    }
    req = nz.from_openai(body)
    assert req.requested_model == "auto"
    assert req.stream is False
    assert req.api_format == "openai"
    assert nz.to_openai(req) == body


def test_openai_roundtrip_stream_and_max_tokens() -> None:
    body = {
        "model": "auto",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 256,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    assert nz.to_openai(nz.from_openai(body)) == body


def test_openai_roundtrip_tool_loop() -> None:
    body = {
        "model": "auto",
        "messages": [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "List the files, then read README.md."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "list_files", "arguments": '{"path": "."}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "README.md\nsrc/",
            },
            {"role": "assistant", "content": "README.md is the entry point."},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files in a directory",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                },
            }
        ],
        "tool_choice": "auto",
    }
    assert nz.to_openai(nz.from_openai(body)) == body


def test_openai_tool_arguments_survive_as_objects() -> None:
    body = {
        "model": "auto",
        "messages": [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{ \"path\": \"x\" }"},
                    }
                ],
            }
        ],
    }
    req = nz.from_openai(body)
    block = req.messages[0].content[0]
    assert block.type == "tool_use"
    assert block.input == {"path": "x"}
    round_tripped = nz.to_openai(req)
    assert json.loads(round_tripped["messages"][0]["tool_calls"][0]["function"]["arguments"]) == {
        "path": "x"
    }


def test_openai_object_content_parts_roundtrip() -> None:
    part = [{"type": "text", "text": "describe this"}, {"type": "image_url", "url": {"raw": "x"}}]
    body = {"model": "auto", "messages": [{"role": "user", "content": part}]}
    req = nz.from_openai(body)
    assert req.messages[0].content[0].text == "describe this"
    assert nz.to_openai(req) == body


def test_from_openai_returns_canonical_request_type() -> None:
    req = nz.from_openai({"model": "qwen3:8b", "messages": []})
    assert isinstance(req, CanonicalRequest)
    assert req.metadata["params"] == {}
