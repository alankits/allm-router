"""Round-trip tests for Anthropic format -> canonical -> Anthropic format.

Phase 1 acceptance: recorded Anthropic requests (with tool_use / tool_result)
pass through and come back structurally unchanged.
"""

from router.core import normalize as nz


def test_anthropic_roundtrip_basic() -> None:
    body = {
        "model": "auto",
        "max_tokens": 1024,
        "system": "You are a coding agent. Be concise.",
        "messages": [
            {"role": "user", "content": "Fix the failing test."},
            {"role": "assistant", "content": [{"type": "text", "text": "Looking at it now."}]},
            {"role": "user", "content": "The test is tests/unit/test_store.py."},
        ],
        "temperature": 0.2,
        "stream": False,
    }
    req = nz.from_anthropic(body)
    assert req.requested_model == "auto"
    assert req.max_tokens == 1024
    assert req.stream is False
    assert req.api_format == "anthropic"
    assert nz.to_anthropic(req) == body


def test_anthropic_roundtrip_block_system_with_cache_control() -> None:
    body = {
        "model": "auto",
        "max_tokens": 512,
        "system": [
            {"type": "text", "text": "System prompt part one.", "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert nz.to_anthropic(nz.from_anthropic(body)) == body


def test_anthropic_roundtrip_tool_use_and_tool_result() -> None:
    body = {
        "model": "auto",
        "max_tokens": 2048,
        "messages": [
            {"role": "user", "content": "Run the tests."},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Running the test suite."},
                    {"type": "tool_use", "id": "toolu_01", "name": "run_tests", "input": {"path": "tests/"}},
                    {"type": "tool_use", "id": "toolu_02", "name": "read_file", "input": {"path": "README.md"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_01", "content": "1 failed, 40 passed"},
                    {"type": "tool_result", "tool_use_id": "toolu_02", "content": "# allm-router"},
                ],
            },
        ],
        "tools": [
            {
                "name": "run_tests",
                "description": "Run the project test suite",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
            {"name": "read_file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
        ],
        "stream": True,
    }
    req = nz.from_anthropic(body)
    assistant = req.messages[1]
    assert [b.type for b in assistant.content] == ["text", "tool_use", "tool_use"]
    assert assistant.content[1].input == {"path": "tests/"}
    results = req.messages[2].content
    assert all(b.type == "tool_result" for b in results)
    assert results[0].tool_use_id == "toolu_01"
    assert nz.to_anthropic(nz.from_anthropic(body)) == body


def test_anthropic_plain_string_content_roundtrip() -> None:
    body = {
        "model": "auto",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "plain string content"}],
    }
    assert nz.to_anthropic(nz.from_anthropic(body)) == body


def test_anthropic_params_preserved() -> None:
    body = {
        "model": "auto",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
        "top_k": 5,
        "stop_sequences": ["STOP"],
        "metadata": {"user_id": "u1"},
    }
    assert nz.to_anthropic(nz.from_anthropic(body)) == body
