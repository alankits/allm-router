"""Golden tests and unit tests for step features (Phase 2 acceptance).

PLAN section 9:
- Golden tests: five recorded transcripts produce exactly the expected feature dictionaries.
- Step index, requests since model switch, tool calls, tool errors, stall detection,
  test failure markers, context tokens, latest user message length, code ratio, distinct files.
"""

from router.core.normalize import from_openai
from router.core.types import Context
from router.features.step import step_features

# ---------------------------------------------------------------------------
# Golden Transcript 1: Simple single-turn greeting
# ---------------------------------------------------------------------------
TRANSCRIPT_1 = {
    "model": "auto",
    "messages": [
        {"role": "user", "content": "Hello, how are you today?"},
    ],
}

EXPECTED_1 = {
    "step_index": 0,
    "turn_index": 1,
    "requests_since_switch": 0,
    "n_messages": 1,
    "has_tools": False,
    "n_tools": 0,
    "n_tool_calls": 0,
    "total_tool_calls": 0,
    "tool_errors_last_3": 0,
    "repeated_tool_call": False,
    "test_failure_markers": False,
    "latest_user_message_length": 25,
    "code_ratio": 0.0,
    "distinct_files": 0,
}

# ---------------------------------------------------------------------------
# Golden Transcript 2: Code review with file paths and markdown code block
# ---------------------------------------------------------------------------
TRANSCRIPT_2 = {
    "model": "auto",
    "messages": [
        {
            "role": "user",
            "content": (
                "Can you review `src/router/cli.py` and `pyproject.toml`?\n"
                "```python\n"
                "def hello():\n"
                "    return 'world'\n"
                "```"
            ),
        },
        {"role": "assistant", "content": "The code in `src/router/cli.py` looks clean."},
        {"role": "user", "content": "```python\nimport sys\nprint(sys.version)\n```"},
    ],
}

EXPECTED_2 = {
    "turn_index": 2,
    "n_messages": 3,
    "has_tools": False,
    "n_tools": 0,
    "n_tool_calls": 0,
    "tool_errors_last_3": 0,
    "repeated_tool_call": False,
    "test_failure_markers": False,
    "distinct_files": 2,  # src/router/cli.py, pyproject.toml
}

# ---------------------------------------------------------------------------
# Golden Transcript 3: Multi-turn tool use with tool results
# ---------------------------------------------------------------------------
TRANSCRIPT_3 = {
    "model": "auto",
    "tools": [
        {"type": "function", "function": {"name": "ls", "parameters": {}}},
        {"type": "function", "function": {"name": "read_file", "parameters": {}}},
    ],
    "messages": [
        {"role": "user", "content": "Please inspect README.md and pyproject.toml."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "ls", "arguments": '{"path": "."}'}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "README.md\npyproject.toml\nsrc/",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "README.md"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "content": "# README\nThis is a sample project.",
        },
        {"role": "user", "content": "Great, thank you!"},
    ],
}

EXPECTED_3 = {
    "turn_index": 2,
    "n_messages": 6,
    "has_tools": True,
    "n_tools": 2,
    "n_tool_calls": 2,
    "tool_errors_last_3": 0,
    "repeated_tool_call": False,
    "test_failure_markers": False,
    "distinct_files": 2,
}

# ---------------------------------------------------------------------------
# Golden Transcript 4: Tool execution error and test failure output
# ---------------------------------------------------------------------------
TRANSCRIPT_4 = {
    "model": "auto",
    "messages": [
        {"role": "user", "content": "Run tests please."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_t1",
                    "type": "function",
                    "function": {"name": "run_command", "arguments": '{"cmd": "pytest"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_t1",
            "content": (
                "=== FAILURES ===\n"
                "FAILED tests/test_core.py::test_eval - AssertionError: assert 1 == 2\n"
                "Traceback (most recent call last):\n"
                "  File 'test_core.py', line 12, in test_eval\n"
                "1 failed in 0.04s"
            ),
        },
        {"role": "user", "content": "Please fix that test failure in test_core.py."},
    ],
}

EXPECTED_4 = {
    "turn_index": 2,
    "n_messages": 4,
    "has_tools": False,
    "n_tools": 0,
    "n_tool_calls": 1,
    "tool_errors_last_3": 1,
    "repeated_tool_call": False,
    "test_failure_markers": True,
    "distinct_files": 2,  # tests/test_core.py, test_core.py
}

# ---------------------------------------------------------------------------
# Golden Transcript 5: Stall signal (repeated identical tool call)
# ---------------------------------------------------------------------------
TRANSCRIPT_5 = {
    "model": "auto",
    "messages": [
        {"role": "user", "content": "Check service status."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_s1",
                    "type": "function",
                    "function": {"name": "get_status", "arguments": '{"service": "db"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_s1", "content": "status: pending"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_s2",
                    "type": "function",
                    "function": {"name": "get_status", "arguments": '{"service": "db"}'},
                }
            ],
        },
    ],
}

EXPECTED_5 = {
    "turn_index": 1,
    "n_messages": 4,
    "has_tools": False,
    "n_tools": 0,
    "n_tool_calls": 2,
    "tool_errors_last_3": 0,
    "repeated_tool_call": True,
    "test_failure_markers": False,
}


def test_golden_transcript_1() -> None:
    req = from_openai(TRANSCRIPT_1)
    feats = step_features(req)
    for k, v in EXPECTED_1.items():
        assert feats[k] == v, f"Mismatch on key {k}: expected {v}, got {feats[k]}"
    assert feats["prompt_chars"] > 0
    assert feats["context_tokens"] > 0


def test_golden_transcript_2() -> None:
    req = from_openai(TRANSCRIPT_2)
    feats = step_features(req)
    for k, v in EXPECTED_2.items():
        assert feats[k] == v, f"Mismatch on key {k}: expected {v}, got {feats[k]}"
    assert feats["code_ratio"] > 0.5


def test_golden_transcript_3() -> None:
    req = from_openai(TRANSCRIPT_3)
    feats = step_features(req)
    for k, v in EXPECTED_3.items():
        assert feats[k] == v, f"Mismatch on key {k}: expected {v}, got {feats[k]}"


def test_golden_transcript_4() -> None:
    req = from_openai(TRANSCRIPT_4)
    feats = step_features(req)
    for k, v in EXPECTED_4.items():
        assert feats[k] == v, f"Mismatch on key {k}: expected {v}, got {feats[k]}"


def test_golden_transcript_5() -> None:
    req = from_openai(TRANSCRIPT_5)
    feats = step_features(req)
    for k, v in EXPECTED_5.items():
        assert feats[k] == v, f"Mismatch on key {k}: expected {v}, got {feats[k]}"


def test_step_features_with_context() -> None:
    req = from_openai(TRANSCRIPT_1)
    ctx = Context(step_index=5, requests_since_switch=3)
    feats = step_features(req, ctx=ctx)
    assert feats["step_index"] == 5
    assert feats["requests_since_switch"] == 3
