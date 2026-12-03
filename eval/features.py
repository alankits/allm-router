"""Feature extraction for offline evaluation (PLAN section 10, step 2).

Every record is converted with the router's own pipeline —
`router.core.normalize.from_openai` + `router.features.step.step_features` —
so offline features are exactly what the live router computes at serve time.

Two feature sets (the key ablation):
- `prompt` — visible in the prompt text alone (length, code ratio, tools...).
- `step`   — prompt features plus session/step signals (turn index, tool
  errors, stalls, test failures, files touched).
"""

from __future__ import annotations

from typing import Any

from router.core.normalize import from_openai
from router.core.types import Context
from router.features.step import step_features

PROMPT_FEATURES = (
    "context_tokens",
    "prompt_chars",
    "n_messages",
    "latest_user_message_length",
    "code_ratio",
    "has_tools",
    "n_tools",
)

STEP_FEATURES = PROMPT_FEATURES + (
    "step_index",
    "turn_index",
    "requests_since_switch",
    "n_tool_calls",
    "tool_errors_last_3",
    "repeated_tool_call",
    "test_failure_markers",
    "distinct_files",
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {"prompt": PROMPT_FEATURES, "step": STEP_FEATURES}


def features_for_record(record: Any) -> dict[str, Any]:
    """RouteRecord -> the full live feature snapshot (prompt + step features)."""
    body: dict[str, Any] = {"model": "eval", "messages": record.messages, "stream": False}
    if record.tools:
        body["tools"] = record.tools
    req = from_openai(body)
    ctx = Context(step_index=record.step_index, requests_since_switch=record.step_index)
    feats = step_features(req, ctx=ctx)
    feats["benchmark"] = record.benchmark  # metadata only, never a model feature
    return feats


def feature_vector(feats: dict[str, Any], names: tuple[str, ...]) -> list[float]:
    """Dense vector in training order; a missing feature is 0.0 (deterministic)."""
    return [float(feats.get(name, 0.0) or 0.0) for name in names]
