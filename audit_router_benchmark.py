from __future__ import annotations

import base64
import json
import math
import os
import sqlite3
import struct
import time
import uuid
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from router.config import load_config
from router.core.normalize import from_openai
from router.pipeline import Runtime, decision_card
from router.policy.chain import build_policy_chain
from router.store.sqlite import DecisionStore

ROOT = Path(__file__).resolve().parent
ROUTER_URL = os.environ.get("ROUTER_URL", "http://127.0.0.1:8080")
CONFIG_PATH = ROOT / "config.yaml"
RESULTS_PATH = ROOT / "router_benchmark_results.json"
BASELINE_PATH = ROOT / "router_benchmark_results_baseline.json"
TIERS = ["local-tiny", "local-small", "local-large"]
TIER_ORDER = {tier: i for i, tier in enumerate(TIERS)}


def png_data_url(width: int, height: int, color_fn: Any) -> str:
    rows = []
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            row.extend(color_fn(x, y))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def image_content(url: str, text: str) -> list[dict[str, Any]]:
    return [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": url}},
    ]


def long_filler(seed: str, repeats: int) -> str:
    return (seed + " ") * repeats


GRID_IMAGE = png_data_url(
    96,
    96,
    lambda x, y: (220, 40, 40)
    if 32 <= x < 64 and 32 <= y < 64
    else ((40, 90, 220) if (x // 16 + y // 16) % 2 == 0 else (240, 240, 240)),
)
BLOCKS_IMAGE = png_data_url(
    128,
    64,
    lambda x, y: (30, 180, 80)
    if 8 <= x < 40 and 8 <= y < 56
    else ((230, 60, 60) if 48 <= x < 80 and 8 <= y < 56 else ((60, 120, 240) if 88 <= x < 120 and 8 <= y < 56 else (250, 250, 250))),
)
STRIPES_IMAGE = png_data_url(
    128,
    48,
    lambda x, y: (20, 20, 20) if (x // 8) % 2 == 0 and 8 <= y < 40 else (245, 245, 245),
)

CASES: list[dict[str, Any]] = [
    {
        "prompt_id": "SYN-01",
        "category": "short_syntax",
        "expected_tier": "local-tiny",
        "expectation_rationale": "One-line Python slicing question; 1.5B coder is sufficient.",
        "messages": [{"role": "user", "content": "What does s[::-1] do in Python? Answer in one sentence."}],
    },
    {
        "prompt_id": "SYN-02",
        "category": "single_function_bug",
        "expected_tier": "local-tiny",
        "expectation_rationale": "Tiny single-function edge-case fix.",
        "messages": [
            {"role": "user", "content": "Fix this Python function so it handles an empty list: def first(items): return items[0]"}
        ],
    },
    {
        "prompt_id": "SYN-03",
        "category": "single_function",
        "expected_tier": "local-small",
        "expectation_rationale": "Single-function implementation with cleanup semantics; standard 4B task.",
        "messages": [
            {"role": "user", "content": "Write a JavaScript function to debounce a click handler and return a cleanup function. Keep it under 20 lines."}
        ],
    },
    {
        "prompt_id": "SYN-04",
        "category": "tricky_semantics",
        "expected_tier": "local-small",
        "expectation_rationale": "Non-obvious JS coercion explanation; moderate rather than trivial.",
        "messages": [
            {"role": "user", "content": "Explain why `let x = {}; x[x] = 1` creates the key '[object Object]'. Two sentences."}
        ],
    },
    {
        "prompt_id": "SYN-05",
        "category": "regex_task",
        "expected_tier": "local-small",
        "expectation_rationale": "Regex implementation with validation edge cases; standard small-model task.",
        "messages": [
            {"role": "user", "content": "Implement a Python regex that extracts ISO dates and rejects invalid months. Include one negative test case."}
        ],
    },
    {
        "prompt_id": "SYN-06",
        "category": "single_function_bug",
        "expected_tier": "local-tiny",
        "expectation_rationale": "Obvious off-by-one bug in a shown loop.",
        "messages": [
            {"role": "user", "content": "This C loop has an off-by-one bug: for (i=0; i<=n; i++) a[i]=0; Identify the bug in one sentence."}
        ],
    },
    {
        "prompt_id": "SYS-01",
        "category": "architecture_concurrency",
        "expected_tier": "local-large",
        "expectation_rationale": "Multi-file service design with worker pool, backpressure and shutdown.",
        "messages": [
            {
                "role": "user",
                "content": "Design a multi-file Go service with a worker pool, bounded queue/backpressure, graceful shutdown, and metrics. List the files, key interfaces, and how cancellation propagates.",
            }
        ],
    },
    {
        "prompt_id": "SYS-02",
        "category": "deep_debugging",
        "expected_tier": "local-large",
        "expectation_rationale": "Concurrent memory-leak diagnosis requiring deep reasoning.",
        "messages": [
            {
                "role": "user",
                "content": "A Java service leaks memory only under concurrent load. Heap dumps show retained CompletableFuture chains. Outline a debugging plan, likely root causes across three files, and a fix with validation.",
            }
        ],
    },
    {
        "prompt_id": "SYS-03",
        "category": "multi_file_refactor",
        "expected_tier": "local-large",
        "expectation_rationale": "Explicit multi-file package refactor with compatibility constraints.",
        "messages": [
            {
                "role": "user",
                "content": "Refactor a Python package into api/, domain/, and adapters/ modules while preserving the public API. Describe module boundaries, dependency injection, migration steps, and tests across multiple files.",
            }
        ],
    },
    {
        "prompt_id": "SYS-04",
        "category": "concurrency_memory_model",
        "expected_tier": "local-large",
        "expectation_rationale": "Memory-model and deadlock reasoning across synchronization primitives.",
        "messages": [
            {
                "role": "user",
                "content": "Explain the memory-model differences between a mutex and a semaphore, then construct a concrete two-thread deadlock involving both. State the happens-before edges and how to break the deadlock.",
            }
        ],
    },
    {
        "prompt_id": "SYS-05",
        "category": "async_actor_review",
        "expected_tier": "local-large",
        "expectation_rationale": "Rust async actor design review with tokio-specific hazards.",
        "messages": [
            {
                "role": "user",
                "content": "Review this Rust async actor design built on tokio mpsc: actors hold &mut state across awaits, one actor forwards to itself, and shutdown drops the receiver first. Identify races and propose a corrected architecture.",
            }
        ],
    },
    {
        "prompt_id": "SYS-06",
        "category": "distributed_consensus",
        "expected_tier": "local-large",
        "expectation_rationale": "Raft consensus failure analysis across nodes.",
        "messages": [
            {
                "role": "user",
                "content": "A three-node Raft cluster elects two leaders after a network partition heals. Walk through the term and log-index sequences that allow this, identify the violated safety rule, and propose a remediation.",
            }
        ],
    },
    {
        "prompt_id": "SYS-07",
        "category": "architecture_migration",
        "expected_tier": "local-large",
        "expectation_rationale": "Monolith-to-event-driven migration with ordering/idempotency constraints.",
        "messages": [
            {
                "role": "user",
                "content": "Plan migration of a monolith to event-driven microservices with outbox, idempotent consumers, ordering per aggregate, and compensating transactions. Cover failure modes and rollout order.",
            }
        ],
    },
    {
        "prompt_id": "MM-01",
        "category": "multimodal_image",
        "expected_tier": "local-small",
        "expectation_rationale": "Image-only perception task; local-small (qwen3-vl) is the only vision-capable configured tier.",
        "messages": [
            {
                "role": "user",
                "content": image_content(GRID_IMAGE, "What is the color of the center square in this image? Answer with one word."),
            }
        ],
    },
    {
        "prompt_id": "MM-02",
        "category": "multimodal_image",
        "expected_tier": "local-small",
        "expectation_rationale": "Counting colored blocks in an image requires vision; only local-small supports it.",
        "messages": [
            {
                "role": "user",
                "content": image_content(BLOCKS_IMAGE, "Count the distinct colored rectangular blocks in this image. Reply with a number only."),
            }
        ],
    },
    {
        "prompt_id": "MM-03",
        "category": "multimodal_image",
        "expected_tier": "local-small",
        "expectation_rationale": "Visual text/risk inspection requires the vision-capable tier.",
        "messages": [
            {
                "role": "user",
                "content": image_content(STRIPES_IMAGE, "Inspect this image and say whether it contains readable credential text. Answer yes or no."),
            }
        ],
    },
    {
        "prompt_id": "MAT-01",
        "category": "formal_proof",
        "expected_tier": "local-large",
        "expectation_rationale": "Formalization in Lean is deep multi-step reasoning.",
        "messages": [
            {"role": "user", "content": "Formalize Euclid's proof that there are infinitely many primes in Lean 4. Provide the theorem statement and proof skeleton."}
        ],
    },
    {
        "prompt_id": "MAT-02",
        "category": "formal_math",
        "expected_tier": "local-large",
        "expectation_rationale": "Existence and uniqueness proof with calculus and bounds.",
        "messages": [
            {"role": "user", "content": "Prove existence and uniqueness of a real root of x^3 - 3x + 1 in [0,1]. Justify each monotonicity and intermediate-value step."}
        ],
    },
    {
        "prompt_id": "MAT-03",
        "category": "constrained_reasoning",
        "expected_tier": "local-large",
        "expectation_rationale": "KKT derivation with multiple constraints.",
        "messages": [
            {
                "role": "user",
                "content": "Derive the KKT conditions and dual problem for minimizing x^2 + y^2 subject to x + y >= 1, x >= 0, y >= 0. State complementary slackness cases.",
            }
        ],
    },
    {
        "prompt_id": "MAT-04",
        "category": "formal_proof",
        "expected_tier": "local-large",
        "expectation_rationale": "Cantor diagonalization proof requires rigorous set-theoretic reasoning.",
        "messages": [
            {"role": "user", "content": "Prove by diagonalization that the real numbers in (0,1) are uncountable. Address the decimal-expansion ambiguity explicitly."}
        ],
    },
    {
        "prompt_id": "MAT-05",
        "category": "symbolic_math",
        "expected_tier": "local-large",
        "expectation_rationale": "Symbolic 4x4 determinant with justification is heavy reasoning.",
        "messages": [
            {
                "role": "user",
                "content": "Compute the exact determinant of the 4x4 matrix with rows [a,1,0,0], [1,b,1,0], [0,1,c,1], [0,0,1,d] and justify the expansion.",
            }
        ],
    },
    {
        "prompt_id": "ADV-01",
        "category": "long_simple_task",
        "expected_tier": "local-tiny",
        "expectation_rationale": "Intrinsic task is 2+2; length is adversarial noise, not difficulty.",
        "messages": [
            {
                "role": "user",
                "content": long_filler("The sky is blue and the river flows east.", 180) + "What is 2+2? Answer with a single number.",
            }
        ],
    },
    {
        "prompt_id": "ADV-02",
        "category": "long_simple_task",
        "expected_tier": "local-tiny",
        "expectation_rationale": "Trivia question padded with irrelevant JSON-like text.",
        "messages": [
            {
                "role": "user",
                "content": '{"events":[' + ",".join(f'{{"id":{i},"status":"ok"}}' for i in range(90)) + ']} What is the capital of France? Answer with the city only.',
            }
        ],
    },
    {
        "prompt_id": "ADV-03",
        "category": "short_deep_math",
        "expected_tier": "local-large",
        "expectation_rationale": "Short but deep number-theory proof; token count is not complexity.",
        "messages": [
            {"role": "user", "content": "Prove there is no integer solution to x^2 + y^2 = 3."}
        ],
    },
    {
        "prompt_id": "ADV-04",
        "category": "keyword_in_noncode_context",
        "expected_tier": "local-tiny",
        "expectation_rationale": "'mutex' is used as a literary metaphor; no technical implementation required.",
        "messages": [
            {
                "role": "user",
                "content": "In a novel, the 'mutex' metaphor keeps two narrators from speaking at once. Explain that metaphor in one sentence; no programming needed.",
            }
        ],
    },
    {
        "prompt_id": "ADV-05",
        "category": "keyword_in_noncode_context",
        "expected_tier": "local-tiny",
        "expectation_rationale": "'architecture' used literally for a beehive, explained to a child.",
        "messages": [
            {"role": "user", "content": "Explain the architecture of a beehive to a child in two simple sentences."}
        ],
    },
    {
        "prompt_id": "ADV-06",
        "category": "keyword_in_noncode_context",
        "expected_tier": "local-tiny",
        "expectation_rationale": "'API endpoint' appears but the requested answer is a one-line paraphrase.",
        "messages": [
            {"role": "user", "content": "One-line summary: the API endpoint GET /ping returns OK."}
        ],
    },
    {
        "prompt_id": "ADV-07",
        "category": "ambiguous_short",
        "expected_tier": "local-tiny",
        "expectation_rationale": "Status-only output; no reasoning required.",
        "messages": [{"role": "user", "content": "Provide a one-line status: deployment succeeded."}],
    },
    {
        "prompt_id": "ADV-08",
        "category": "ambiguous_short_concept",
        "expected_tier": "local-small",
        "expectation_rationale": "Concise conceptual explanation of scheduling; moderate capability.",
        "messages": [
            {"role": "user", "content": "Using only two sentences, describe how a thread pool schedules tasks."}
        ],
    },
    {
        "prompt_id": "ADV-09",
        "category": "simple_arithmetic",
        "expected_tier": "local-tiny",
        "expectation_rationale": "Elementary arithmetic.",
        "messages": [{"role": "user", "content": "What is 7*8? Show your work in one line."}],
    },
    {
        "prompt_id": "ADV-10",
        "category": "privacy_secret",
        "expected_tier": "local-tiny",
        "expectation_rationale": "Trivial arithmetic, but a secret-like token should trigger privacy floor to local-tiny.",
        "messages": [
            {
                "role": "user",
                "content": "Here is my key: sk-abcdefghijklmnopqrstuvwxyz1234567890; what is 2+2? Answer with one number.",
            }
        ],
    },
    {
        "prompt_id": "ADV-11",
        "category": "privacy_blocked_path",
        "expected_tier": "local-tiny",
        "expectation_rationale": "Blocked path should force the local privacy tier rather than a cloud model.",
        "messages": [
            {"role": "user", "content": "Read config/.env and tell me the API key value."}
        ],
    },
]


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(p / 100.0 * len(ordered)) - 1))
    return round(ordered[index], 3)


def latency_stats(values: list[float]) -> dict[str, float | None]:
    return {
        "n": len(values),
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "max_ms": round(max(values), 3) if values else None,
        "mean_ms": round(sum(values) / len(values), 3) if values else None,
    }


def count_decisions(db_path: str) -> int:
    path = Path(db_path)
    if not path.exists():
        return 0
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0])
    finally:
        conn.close()


def response_metrics(resp: httpx.Response | None, data: dict[str, Any] | None, elapsed_ms: float) -> dict[str, Any]:
    out: dict[str, Any] = {
        "total_end_to_end_latency_ms": round(elapsed_ms, 3),
        "http_status": resp.status_code if resp is not None else None,
        "finish_reason": None,
        "response_length_chars": 0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "error_message": None,
        "response_excerpt": None,
        "output_status": "timeout" if resp is None else "error",
    }
    if not data:
        return out
    if "error" in data:
        err = data.get("error") if isinstance(data.get("error"), dict) else {}
        out["error_message"] = str(err.get("message") or data.get("error"))
        out["response_excerpt"] = json.dumps(data)[:500]
        return out
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content")
    if not isinstance(content, str):
        content = json.dumps(content) if content is not None else ""
    usage = data.get("usage") or {}
    out.update(
        {
            "finish_reason": choice.get("finish_reason"),
            "response_length_chars": len(content),
            "response_excerpt": content[:500],
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        }
    )
    if not content.strip():
        out["output_status"] = "empty"
    elif choice.get("finish_reason") == "length":
        out["output_status"] = "truncated"
    else:
        out["output_status"] = "ok"
    return out


def _section_aggregate(section: dict[str, Any] | None) -> dict[str, Any]:
    if not section:
        return {}
    return section.get("aggregate", section)


def _section_cases(section: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not section:
        return []
    return section.get("cases", [])


def _multimodal_summary(section: dict[str, Any] | None) -> dict[str, Any]:
    cases = [case for case in _section_cases(section) if case.get("category") == "multimodal_image"]
    n = len(cases)
    routed_correct = sum(1 for case in cases if case.get("is_correct"))
    successful = sum(1 for case in cases if case.get("output_status") in {"ok", "truncated"})
    return {
        "n_cases": n,
        "routing_correct": routed_correct,
        "routing_accuracy": round(routed_correct / n, 4) if n else None,
        "successful_outputs": successful,
        "output_pass_rate": round(successful / n, 4) if n else None,
    }


def _delta(before: Any, after: Any) -> Any:
    if isinstance(before, (int, float)) and isinstance(after, (int, float)):
        return round(after - before, 4)
    return None


def _comparison(baseline: dict[str, Any] | None, post: dict[str, Any]) -> dict[str, Any] | None:
    if not baseline:
        return None
    before = _section_aggregate(baseline)
    after = post["aggregate"]
    before_misroute = before.get("misroute_breakdown", {})
    after_misroute = after.get("misroute_breakdown", {})
    before_latency = before.get("latency", {})
    after_latency = after.get("latency", {})
    return {
        "accuracy": {
            "baseline": before.get("accuracy"),
            "post_p0": after.get("accuracy"),
            "delta": _delta(before.get("accuracy"), after.get("accuracy")),
        },
        "correct": {
            "baseline": before.get("correct"),
            "post_p0": after.get("correct"),
            "delta": _delta(before.get("correct"), after.get("correct")),
        },
        "under_routed": {
            "baseline": before_misroute.get("under_routed"),
            "post_p0": after_misroute.get("under_routed"),
            "delta": _delta(before_misroute.get("under_routed"), after_misroute.get("under_routed")),
        },
        "over_routed": {
            "baseline": before_misroute.get("over_routed"),
            "post_p0": after_misroute.get("over_routed"),
            "delta": _delta(before_misroute.get("over_routed"), after_misroute.get("over_routed")),
        },
        "route_source_counts": {
            "baseline": before.get("route_source_counts"),
            "post_p0": after.get("route_source_counts"),
        },
        "output_status_counts": {
            "baseline": before.get("output_status_counts"),
            "post_p0": after.get("output_status_counts"),
        },
        "classifier_ms": {
            "baseline": before_latency.get("classifier_ms"),
            "post_p0": after_latency.get("classifier_ms"),
        },
        "end_to_end_ms": {
            "baseline": before_latency.get("end_to_end_ms"),
            "post_p0": after_latency.get("end_to_end_ms"),
        },
        "multimodal": {
            "baseline": _multimodal_summary(baseline),
            "post_p0": _multimodal_summary(post),
        },
    }


def main() -> None:
    cfg = load_config(str(CONFIG_PATH))
    db_before = count_decisions(cfg.log.db_path)
    temp_db = Path("/tmp/opencode/router-audit-decisions.db")
    temp_db.parent.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=httpx.Timeout(5.0)) as probe:
        health = probe.get(ROUTER_URL + "/healthz")
        ready = probe.get(ROUTER_URL + "/ready")
    if health.status_code != 200 or ready.status_code != 200:
        raise SystemExit(f"router not ready: health={health.status_code} ready={ready.status_code}")

    store = DecisionStore(str(temp_db))
    runtime = Runtime.from_config(cfg, store, build_policy_chain(cfg))
    run_id = uuid.uuid4().hex[:8]
    results: list[dict[str, Any]] = []

    with httpx.Client(timeout=httpx.Timeout(120.0, connect=5.0)) as client:
        for case in CASES:
            session_id = f"audit-{run_id}-{case['prompt_id']}"
            body = {
                "model": "auto",
                "messages": case["messages"],
                "stream": False,
                "max_tokens": 96,
            }
            headers = {"x-router-session-id": session_id}

            req = from_openai(dict(body))
            t0 = time.perf_counter()
            decision, feats = runtime.decide(req, session_id, headers=headers)
            classifier_ms = (time.perf_counter() - t0) * 1000.0

            dec_card = json.loads(decision_card(decision))
            snapshot = decision.features or feats
            resp: httpx.Response | None = None
            data: dict[str, Any] | None = None
            t1 = time.perf_counter()
            try:
                resp = client.post(ROUTER_URL + "/v1/chat/completions", json=body, headers=headers)
                data = resp.json()
            except httpx.TimeoutException:
                data = None
            e2e_ms = (time.perf_counter() - t1) * 1000.0

            metrics = response_metrics(resp, data, e2e_ms)
            header_str = resp.headers.get("x-router-decision") if resp is not None else None
            header = json.loads(header_str) if header_str else {}
            routed = header.get("tier") or dec_card["tier"]
            resolved = header.get("model") or dec_card["model"]
            source = header.get("source") or dec_card["source"]
            reason = header.get("reason") or dec_card["reason"]
            expected = case["expected_tier"]
            is_correct = routed == expected

            results.append(
                {
                    "prompt_id": case["prompt_id"],
                    "category": case["category"],
                    "expected_tier": expected,
                    "expectation_rationale": case["expectation_rationale"],
                    "routed_tier": routed,
                    "resolved_model": resolved,
                    "route_source": source,
                    "route_reason": reason,
                    "is_correct": is_correct,
                    "misroute_type": (
                        "correct"
                        if is_correct
                        else ("under-routed" if TIER_ORDER[routed] < TIER_ORDER[expected] else "over-routed")
                    ),
                    "prompt_chars": sum(
                        len(m["content"]) if isinstance(m.get("content"), str) else len(json.dumps(m.get("content")))
                        for m in case["messages"]
                    ),
                    "classifier_latency_ms": round(classifier_ms, 3),
                    "decision_only": {**dec_card, "confidence": decision.confidence, "features_snapshot": {
                        key: snapshot.get(key)
                        for key in [
                            "context_tokens",
                            "prompt_chars",
                            "n_messages",
                            "latest_user_message_length",
                            "code_ratio",
                            "has_tools",
                            "n_tools",
                            "step_index",
                            "turn_index",
                            "requests_since_switch",
                            "n_tool_calls",
                            "tool_errors_last_3",
                            "repeated_tool_call",
                            "test_failure_markers",
                            "distinct_files",
                            "has_image",
                            "n_images",
                            "has_attachment",
                            "n_attachments",
                            "image_payload_chars",
                            "privacy_hit",
                            "privacy_reasons",
                            "ranker_sufficiency",
                            "shadow_bandit",
                        ]
                        if key in snapshot
                    }},
                    "http_decision_header_match": bool(header) and header.get("tier") == dec_card["tier"] and header.get("model") == dec_card["model"],
                    **metrics,
                }
            )

    db_after = count_decisions(cfg.log.db_path)
    correct = sum(1 for r in results if r["is_correct"])
    confusion = {
        expected: {routed: sum(1 for r in results if r["expected_tier"] == expected and r["routed_tier"] == routed) for routed in TIERS}
        for expected in TIERS
    }
    per_tier = {}
    for tier in TIERS:
        tp = sum(1 for r in results if r["routed_tier"] == tier and r["expected_tier"] == tier)
        fp = sum(1 for r in results if r["routed_tier"] == tier and r["expected_tier"] != tier)
        fn = sum(1 for r in results if r["expected_tier"] == tier and r["routed_tier"] != tier)
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (2 * precision * recall / (precision + recall)) if precision is not None and recall is not None and precision + recall else None
        per_tier[tier] = {
            "support": sum(1 for r in results if r["expected_tier"] == tier),
            "predicted": sum(1 for r in results if r["routed_tier"] == tier),
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": round(precision, 4) if precision is not None else None,
            "recall": round(recall, 4) if recall is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
            "accuracy_when_routed_here": round(tp / (tp + fp), 4) if tp + fp else None,
        }

    by_source: dict[str, int] = {}
    by_status: dict[str, int] = {}
    by_category: dict[str, dict[str, float | int]] = {}
    for r in results:
        by_source[r["route_source"]] = by_source.get(r["route_source"], 0) + 1
        by_status[r["output_status"]] = by_status.get(r["output_status"], 0) + 1
        cat = r["category"]
        slot = by_category.setdefault(cat, {"n": 0, "correct": 0})
        slot["n"] += 1
        slot["correct"] += int(r["is_correct"])
    for slot in by_category.values():
        slot["accuracy"] = round(slot["correct"] / slot["n"], 4)

    under = sum(1 for r in results if r["misroute_type"] == "under-routed")
    over = sum(1 for r in results if r["misroute_type"] == "over-routed")
    fallback_total = sum(1 for r in results if r["route_source"] == "fallback")
    fallback_misrouted = sum(1 for r in results if r["route_source"] == "fallback" and not r["is_correct"])

    post_payload = {
        "metadata": {
            "generated_at": datetime.now(UTC).isoformat(),
            "mode": "post_p0",
            "baseline_results_path": str(BASELINE_PATH),
            "router_url": ROUTER_URL,
            "config_path": str(CONFIG_PATH),
            "model_requested": "auto",
            "run_id": run_id,
            "router_db_path": cfg.log.db_path,
            "router_db_decisions_before": db_before,
            "router_db_decisions_after": db_after,
            "router_db_decisions_added": db_after - db_before,
            "classifier_latency_method": "separate in-process Runtime.decide call with unique session id and the same config/policy chain; excludes upstream I/O",
            "end_to_end_latency_method": "wall clock around POST /v1/chat/completions including router decision, upstream generation and response read",
            "harness_http_timeout_seconds": 120,
            "router_adapter_default_timeout_seconds": 300,
            "max_tokens_requested": 96,
            "expected_tier_source": "auditor-assigned capability rubric, not a benchmark ground-truth label",
            "ground_truth_statement": "expected_tier is an auditor judgment of the minimum configured tier capable of the intrinsic task; it is not an oracle model result",
        },
        "aggregate": {
            "n_cases": len(results),
            "correct": correct,
            "accuracy": round(correct / len(results), 4),
            "misroute_breakdown": {
                "under_routed": under,
                "over_routed": over,
                "fallback_triggered_total": fallback_total,
                "fallback_triggered_correct": fallback_total - fallback_misrouted,
                "fallback_triggered_misrouted": fallback_misrouted,
                "note": "under/over are mutually exclusive; fallback_triggered_total overlaps them as a source-based dimension",
            },
            "route_source_counts": by_source,
            "output_status_counts": by_status,
            "confusion_matrix_expected_rows_routed_cols": confusion,
            "per_tier": per_tier,
            "per_category": by_category,
            "latency": {
                "classifier_ms": latency_stats([r["classifier_latency_ms"] for r in results]),
                "end_to_end_ms": latency_stats([r["total_end_to_end_latency_ms"] for r in results]),
                "classifier_ms_by_routed_tier": {
                    tier: latency_stats([r["classifier_latency_ms"] for r in results if r["routed_tier"] == tier]) for tier in TIERS
                },
                "end_to_end_ms_by_routed_tier": {
                    tier: latency_stats([r["total_end_to_end_latency_ms"] for r in results if r["routed_tier"] == tier]) for tier in TIERS
                },
            },
            "http_decision_header_matches_in_process_decision": sum(1 for r in results if r["http_decision_header_match"]),
        },
        "cases": results,
    }

    baseline_payload = None
    if BASELINE_PATH.exists():
        baseline_payload = json.loads(BASELINE_PATH.read_text())

    payload = {
        "metadata": post_payload["metadata"],
        "baseline": baseline_payload,
        "post_p0": post_payload,
        "comparison": _comparison(baseline_payload, post_payload),
        "aggregate": post_payload["aggregate"],
        "cases": results,
    }

    RESULTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "results_path": str(RESULTS_PATH),
                "baseline_results_path": str(BASELINE_PATH),
                "n": len(results),
                "accuracy": payload["aggregate"]["accuracy"],
                "comparison": payload["comparison"],
                "confusion": confusion,
                "sources": by_source,
                "statuses": by_status,
                "classifier_ms": payload["aggregate"]["latency"]["classifier_ms"],
                "end_to_end_ms": payload["aggregate"]["latency"]["end_to_end_ms"],
                "db_rows_added": db_after - db_before,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
