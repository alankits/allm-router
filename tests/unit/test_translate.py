"""Translation tests (Phase 1 acceptance): every tool ID and argument survives.

An Anthropic request with two tool calls converted to OpenAI format and back
keeps every tool id and argument; OpenAI responses become Anthropic content
blocks, including streamingly.
"""


import json

from router.core import normalize as nz
from router.core.translate import AnthropicStreamBuilder, openai_to_anthropic_response

# Built in pieces so the partial-JSON pieces stay readable.
ARGS_ONE = {"path": "."}
ARGS_FULL = json.dumps(ARGS_ONE)
ARGS_HALF = ARGS_FULL[:5]


ANTHROPIC_BODY = {
    "model": "auto",
    "max_tokens": 512,
    "system": "Use tools.",
    "messages": [
        {"role": "user", "content": "Run the tests, then read the README."},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_a", "name": "run_tests", "input": {"path": "tests/"}},
                {"type": "tool_use", "id": "toolu_b", "name": "read_file", "input": {"path": "README.md"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_a", "content": "1 failed, 40 passed"},
                {"type": "tool_result", "tool_use_id": "toolu_b", "content": "# allm-router"},
            ],
        },
    ],
    "tools": [
        {"name": "run_tests", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
        {"name": "read_file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
    ],
}


def test_anthropic_request_translates_to_openai_keeping_tool_ids_and_args() -> None:
    req = nz.from_anthropic(ANTHROPIC_BODY)
    openai_body = nz.to_openai(req)
    # system message first (OpenAI shape keeps it as a role message), then the user turn
    assert openai_body["messages"][0]["role"] == "system"
    # assistant tool_use -> assistant tool_calls
    assistant = openai_body["messages"][2]
    assert assistant["role"] == "assistant"
    calls = assistant["tool_calls"]
    assert [c["id"] for c in calls] == ["toolu_a", "toolu_b"]
    assert [json.loads(c["function"]["arguments"]) for c in calls] == [
        {"path": "tests/"},
        {"path": "README.md"},
    ]
    # user tool_result blocks -> role:"tool" messages with matching ids
    tool_msgs = openai_body["messages"][3:5]
    assert [m["tool_call_id"] for m in tool_msgs] == ["toolu_a", "toolu_b"]
    assert tool_msgs[0]["content"] == "1 failed, 40 passed"
    # tools translated to OpenAI function format
    assert openai_body["tools"][0] == {
        "type": "function",
        "function": {"name": "run_tests", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
    }


def test_openai_response_translates_back_to_anthropic() -> None:
    openai_resp = {
        "id": "chatcmpl_1",
        "object": "chat.completion",
        "model": "qwen3:8b",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Running tests.",
                    "tool_calls": [
                        {
                            "id": "call_9",
                            "type": "function",
                            "function": {"name": "run_tests", "arguments": ARGS_FULL},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8},
    }
    anthrop = openai_to_anthropic_response(openai_resp, model="qwen3:8b")
    assert anthrop["type"] == "message"
    assert anthrop["stop_reason"] == "tool_use"
    text_block, tool_block = anthrop["content"]
    assert text_block == {"type": "text", "text": "Running tests."}
    assert tool_block == {"type": "tool_use", "id": "call_9", "name": "run_tests", "input": ARGS_ONE}
    assert anthrop["usage"] == {"input_tokens": 12, "output_tokens": 8}


def _events(builder: AnthropicStreamBuilder, chunks: list[dict | None]) -> list[dict]:
    out: list[dict] = []
    for chunk in chunks:
        out.extend(json.loads(e.split("\ndata: ")[1]) for e in builder.feed(chunk))
    return out


def test_stream_builder_event_grammar_text_only() -> None:
    builder = AnthropicStreamBuilder("qwen3:8b")
    parsed = _events(
        builder,
        [
            {"choices": [{"delta": {"content": "he"}}]},
            {"choices": [{"delta": {"content": "llo"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            None,
        ],
    )
    types = [p["type"] for p in parsed]
    assert types[:2] == ["message_start", "content_block_start"]
    assert types.count("content_block_delta") == 2
    assert types[4:7] == ["content_block_stop", "message_delta", "message_stop"]
    deltas = [p for p in parsed if p["type"] == "content_block_delta"]
    joined = "".join(d["delta"]["text"] for d in deltas)
    assert joined == "hello"
    message_delta = next(p for p in parsed if p["type"] == "message_delta")
    assert message_delta["delta"]["stop_reason"] == "end_turn"


def test_stream_builder_tool_use_blocks() -> None:
    builder = AnthropicStreamBuilder("m")
    parsed = _events(
        builder,
        [
            {"choices": [{"delta": {"content": "calling"}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_a", "function": {"name": "run_tests", "arguments": ARGS_HALF}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ARGS_FULL[5:]}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            None,
        ],
    )
    starts = [p for p in parsed if p["type"] == "content_block_start"]
    tool_start = next(s for s in starts if s["content_block"]["type"] == "tool_use")
    assert tool_start["content_block"]["id"] == "call_a"
    assert tool_start["content_block"]["name"] == "run_tests"
    json_deltas = [p for p in parsed if p["type"] == "content_block_delta" and p["delta"]["type"] == "input_json_delta"]
    assert json.loads("".join(d["delta"]["partial_json"] for d in json_deltas)) == ARGS_ONE
    message_delta = next(p for p in parsed if p["type"] == "message_delta")
    assert message_delta["delta"]["stop_reason"] == "tool_use"
    assert parsed[-1]["type"] == "message_stop"


def test_text_block_closed_before_tool_block_opens() -> None:
    builder = AnthropicStreamBuilder("m")
    parsed = _events(
        builder,
        [
            {"choices": [{"delta": {"content": "ok"}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "f"}}]}}]},
        ],
    )
    types = [p["type"] for p in parsed]
    idx_first_start = types.index("content_block_start")
    idx_stop = types.index("content_block_stop")
    idx_second_start = types.index("content_block_start", idx_first_start + 1)
    assert idx_first_start < idx_stop < idx_second_start
