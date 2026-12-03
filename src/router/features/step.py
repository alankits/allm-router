"""Step features, computed from the request alone, no model calls (Phase 2).

PLAN section 9:
- step index in the session and requests since the last model switch
- total tool calls; tool errors in the last 3 steps
- repeated identical tool call (a stall signal)
- test-output markers in the latest tool result (failed tests, tracebacks)
- context size in tokens; latest user message length; share of code in the latest message
- number of distinct files mentioned so far
"""

from __future__ import annotations

import json
import re
from typing import Any

from router.core.types import Block, CanonicalRequest, Context, Message

CHARS_PER_TOKEN = 4

_TEST_FAIL_PATTERNS = re.compile(
    r"(?i)(?:===+ FAILURES ===+|FAILED \(failures=|\bFAILED \(errors=|\bFAIL:|\bAssertionError\b|===+ [0-9]+ failed|tests? failed|ERRORS!|Traceback \(most recent call last\):)"
)

_TOOL_ERROR_PATTERNS = re.compile(
    r"(?i)\b(error|exception|traceback|failed|fatal|exit code [1-9]|command failed)\b"
)

_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_\-+]+)?\n?(.*?)```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")

_FILE_PATH_RE = re.compile(
    r"(?:(?:\.\.?/|/|[a-zA-Z0-9_\-]+/)[a-zA-Z0-9_.\-/]+|\b[a-zA-Z0-9_\-]+\.(?:py|js|ts|tsx|jsx|json|yaml|yml|toml|md|txt|html|css|c|cpp|h|hpp|rs|go|sh|sql|rb|java|kt|lock))\b"
)
_URL_CLEAN_RE = re.compile(r"https?://[^\s/$.?#].[^\s]*")
_VERSION_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")

_IMAGE_PART_TYPES = {"image", "image_url", "input_image", "image_base64"}


def _block_part_type(block: Block) -> str:
    raw = block.raw if isinstance(block.raw, dict) else {}
    return str(raw.get("type") or block.type or "").lower()


def _block_is_image(block: Block) -> bool:
    part_type = _block_part_type(block)
    if part_type in _IMAGE_PART_TYPES:
        return True
    raw = block.raw if isinstance(block.raw, dict) else {}
    if "image_url" in raw or "image_base64" in raw:
        return True
    source = raw.get("source")
    if isinstance(source, dict) and raw.get("type") == "image":
        return True
    media_type = str(raw.get("media_type") or raw.get("mime_type") or "")
    return media_type.startswith("image/")


def _message_text(message: Message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.text or "" for b in content if getattr(b, "text", None))
    return ""


def _extract_tool_calls(message: Message) -> list[tuple[str, str]]:
    """Extract tool calls as (tool_name, normalized_args_json)."""
    calls: list[tuple[str, str]] = []
    content = message.content
    if isinstance(content, list):
        for b in content:
            if isinstance(b, Block) and b.type == "tool_use":
                name = b.name or ""
                inp = b.input if b.input is not None else {}
                try:
                    args_str = json.dumps(inp, sort_keys=True)
                except Exception:
                    args_str = str(inp)
                calls.append((name, args_str))
    return calls


def _extract_tool_results(message: Message) -> list[tuple[str, bool]]:
    """Extract (result_text, is_explicit_error) for tool outputs."""
    results: list[tuple[str, bool]] = []
    if message.role == "tool":
        text = _message_text(message)
        results.append((text, False))
        return results

    content = message.content
    if isinstance(content, list):
        for b in content:
            if isinstance(b, Block) and b.type == "tool_result":
                is_err = bool(b.extra.get("is_error"))
                results.append((b.text or "", is_err))
    return results


def _calculate_code_ratio(text: str) -> float:
    if not text or not text.strip():
        return 0.0

    total_len = len(text)
    code_chars = 0

    # 1. Block fences
    for match in _CODE_FENCE_RE.finditer(text):
        code_chars += len(match.group(0))

    if code_chars >= total_len * 0.9:
        return 1.0

    # 2. Inline code
    for match in _INLINE_CODE_RE.finditer(text):
        code_chars += len(match.group(0))

    if code_chars >= total_len * 0.9:
        return 1.0

    # 3. Code-like lines (indentation or common keywords), bounded for speed
    lines = text.splitlines()
    check_lines = lines[:1000] if len(lines) > 1000 else lines
    scale = len(lines) / len(check_lines) if check_lines else 1.0
    line_code_chars = 0

    for line in check_lines:
        stripped = line.strip()
        if (
            line.startswith(("    ", "\t"))
            and stripped
            and not stripped.startswith(("-", "*", "1."))
        ) or stripped.startswith(
            (
                "import ",
                "from ",
                "def ",
                "class ",
                "return ",
                "const ",
                "let ",
                "var ",
                "function ",
                "async ",
                "export ",
                "if (",
                "for (",
                "while (",
            )
        ) or (stripped.endswith(";") and " " in stripped):
            line_code_chars += len(line)

    code_chars += int(line_code_chars * scale)
    ratio = min(1.0, code_chars / total_len)
    return round(ratio, 4)


def _extract_files_from_text(text: str) -> set[str]:
    files = set()
    # Limit scanning to first 50K chars if context is massive, or scan directly
    scan_text = text if len(text) <= 50000 else text[:50000]
    for m in _FILE_PATH_RE.finditer(scan_text):
        token = m.group(0).strip("/.")
        if (
            token
            and not _VERSION_RE.match(token)
            and not token.startswith(("http:", "https:"))
            and not token.endswith((".com", ".org", ".net", ".io", ".edu"))
        ):
            files.add(token)
    return files


def step_features(
    req: CanonicalRequest,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Compute step and session features without making any model or network calls."""
    all_tool_calls: list[tuple[str, str]] = []
    all_tool_results: list[tuple[str, bool]] = []
    files_mentioned: set[str] = set()
    user_messages: list[str] = []
    prompt_chars = 0
    n_images = 0
    n_attachments = 0
    image_payload_chars = 0

    for msg in req.messages:
        text = _message_text(msg)
        prompt_chars += len(text)
        files_mentioned.update(_extract_files_from_text(text))

        if msg.role == "user":
            user_messages.append(text)

        if isinstance(msg.content, list):
            for block in msg.content:
                if not isinstance(block, Block) or block.raw is None:
                    continue
                n_attachments += 1
                if _block_is_image(block):
                    n_images += 1
                    try:
                        image_payload_chars += len(json.dumps(block.raw, default=str))
                    except Exception:
                        image_payload_chars += len(str(block.raw))

        all_tool_calls.extend(_extract_tool_calls(msg))
        all_tool_results.extend(_extract_tool_results(msg))

    # Tool definitions in request count toward prompt chars
    if req.tools:
        tools_str = json.dumps(req.tools)
        prompt_chars += len(tools_str)

    # Latest user message
    latest_user_text = user_messages[-1] if user_messages else ""
    latest_user_len = len(latest_user_text)
    code_ratio = _calculate_code_ratio(latest_user_text)

    # Total tool calls
    n_tool_calls = len(all_tool_calls)

    # Stall detection: repeated identical tool call
    repeated_tool_call = False
    if n_tool_calls >= 2:
        latest_call = all_tool_calls[-1]
        if latest_call in all_tool_calls[:-1]:
            repeated_tool_call = True

    # Tool errors in last 3 tool results
    recent_results = all_tool_results[-3:] if all_tool_results else []
    tool_errors_last_3 = 0
    for res_text, is_err in recent_results:
        if is_err or bool(_TOOL_ERROR_PATTERNS.search(res_text)):
            tool_errors_last_3 += 1

    # Test failure markers in latest tool result
    test_failure_markers = False
    if all_tool_results:
        latest_result_text, _ = all_tool_results[-1]
        test_failure_markers = bool(_TEST_FAIL_PATTERNS.search(latest_result_text))

    # Session / step indices
    step_idx = ctx.step_index if ctx else max(0, len(user_messages) - 1)
    reqs_since_switch = ctx.requests_since_switch if ctx else 0
    turn_idx = len(user_messages)

    return {
        "step_index": step_idx,
        "turn_index": turn_idx,
        "requests_since_switch": reqs_since_switch,
        "n_messages": len(req.messages),
        "prompt_chars": prompt_chars,
        "context_tokens": prompt_chars // CHARS_PER_TOKEN,
        "has_tools": bool(req.tools),
        "n_tools": len(req.tools) if req.tools else 0,
        "n_tool_calls": n_tool_calls,
        "total_tool_calls": n_tool_calls,
        "tool_errors_last_3": tool_errors_last_3,
        "repeated_tool_call": repeated_tool_call,
        "test_failure_markers": test_failure_markers,
        "latest_user_message_length": latest_user_len,
        "code_ratio": code_ratio,
        "distinct_files": len(files_mentioned),
        "has_image": n_images > 0,
        "n_images": n_images,
        "has_attachment": n_attachments > 0,
        "n_attachments": n_attachments,
        "image_payload_chars": image_payload_chars,
    }
