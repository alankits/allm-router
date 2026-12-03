"""Outcome signals (Phase 4): what the *next* step says about the last decision.

All signals are readable from a later request in the same session, so no agent
cooperation is needed (PLAN section 11): a tool error or failing test that
appears after the step is bad, a repeated identical tool call (stall) is bad,
passing-test markers are good, and a correction-style user message is bad
(heuristic). An explicit `router feedback <session> good|bad` command is a
strong signal handled in the store, not here.
"""

from __future__ import annotations

import re
from typing import Any

# Good: test/verification output markers that indicate success validation.
_PASSING_RE = re.compile(
    r"(?i)(?:\b[0-9,]+ passed\b|\ball (?:tests|checks) passed\b|\b(?:✓|✔)\b|"
    r"\bsuccess(?:fully)? (?:applied|installed|deployed)\b|\bno (?:errors|failures)\b)"
)

# Bad (heuristic): the user pushing back on what just happened.
_CORRECTION_RE = re.compile(
    r"(?i)\b(?:revert|undo|rollback|wrong (?:file|change|approach|model)|"
    r"you (?:broke|missed|changed)|that('s| is) (?:wrong|not it|not what)|"
    r"try again|redo|re-?do it|didn'?t work|back out)\b"
)


def passing_test_markers(text: str) -> bool:
    """True when verification-style output suggests the task succeeded."""
    return bool(_PASSING_RE.search(text or ""))


def correction_after_step(text: str) -> bool:
    """Heuristic: the user's next message asks to revert or try again."""
    return bool(_CORRECTION_RE.search(text or ""))


def _latest_tool_text_and_user_text(req: Any) -> tuple[str, str]:
    """Latest tool-result text and latest user message text from a request."""
    latest_tool_text = ""
    latest_user_text = ""
    blocks = []
    for message in getattr(req, "messages", []) or []:
        content = getattr(message, "content", None)
        if isinstance(content, str):
            blocks.append((getattr(message, "role", ""), content))
        elif isinstance(content, list):
            for block in content:
                text = getattr(block, "text", None)
                btype = getattr(block, "type", "")
                if text:
                    blocks.append((btype or getattr(message, "role", ""), text))
    for kind, text in blocks:
        if kind in {"tool", "tool_result"}:
            latest_tool_text = text
    for role, text in blocks:
        if role == "user":
            latest_user_text = text
    return latest_tool_text, latest_user_text


def outcome_signals(feats: dict[str, Any], req: Any) -> dict[str, bool]:
    """Bad/good signals for the step that *preceded* this request.

    `feats` is the feature snapshot computed for this (current) request: it
    already aggregates everything visible below the pending step, e.g.
    `tool_errors_last_3`, `repeated_tool_call` and `test_failure_markers`
    (Phase 2 step features). The correction heuristic reads the user's newest
    message; passing markers read the latest tool output.
    """
    tool_text, user_text = _latest_tool_text_and_user_text(req)
    tool_error = bool(feats.get("tool_errors_last_3", 0))
    test_failure = bool(feats.get("test_failure_markers", False))
    stall = bool(feats.get("repeated_tool_call", False))
    correction = correction_after_step(user_text)
    bad = tool_error or test_failure or stall or correction
    passing = passing_test_markers(tool_text) or passing_test_markers(user_text)
    return {
        "tool_error": tool_error,
        "test_failure": test_failure,
        "stall": stall,
        "correction": correction,
        "passing": passing,
        "bad": bad,
    }
