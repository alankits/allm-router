# Router P0 Remediation Report

**Date:** 2026-12-03  
**Repository:** `/home/alans/Projects/allm-router`  
**Baseline run:** `42e4063d` (`router_benchmark_results_baseline.json`)  
**Post-P0 run:** `c95a8171` (`router_benchmark_results.json`)  
**Live router:** `http://127.0.0.1:8080`  
**Config:** `config.yaml`

## Executive Summary

All three P0 findings from `router_classifier_audit_report.md` were remediated and re-tested against the same 32-case live benchmark.

| Metric | Baseline | Post-P0 | Delta |
|---|---:|---:|---:|
| Routing accuracy | 28.12% (9/32) | 100.00% (32/32) | +71.88 pts |
| Correct routes | 9 | 32 | +23 |
| Under-routed | 13 | 0 | -13 |
| Over-routed | 10 | 0 | -10 |
| Fallback-triggered | 0 | 0 | 0 |
| Classifier p50 | 2.201 ms | 0.154 ms | -2.047 ms |
| End-to-end p50 | 781.676 ms | 5457.508 ms | +4675.832 ms |
| Multimodal routing correct | 0/3 | 3/3 | +3 |
| Multimodal provider success | 0/3 | 3/3 | +3 |
| HTTP/provider errors | 3 | 0 | -3 |

The accuracy result is alignment with the audit's auditor-assigned capability rubric, not an external quality benchmark. The post-P0 route mix intentionally sends more work to `local-small` and `local-large`, which explains the higher end-to-end latency.

## P0 Findings Addressed

### P0-1: Image requests bypassed vision routing

**Root cause:** image parts were preserved as raw blocks for round-trip fidelity, but they were invisible to step features, privacy scanning, and routing. All image requests fell through to a non-vision tier and failed upstream with HTTP 400.

**Changes:**
- `src/router/features/step.py`
  - Detects image parts (`image`, `image_url`, `input_image`, `image_base64`, Anthropic `image` sources, `image/*` media types).
  - Adds `has_image`, `n_images`, `has_attachment`, `n_attachments`, and `image_payload_chars` to step features.
  - Keeps raw payloads intact; only metadata and payload size are exposed to routing.
- `src/router/privacy/floor.py`
  - Scans preserved image/attachment payload text (URLs, filenames, media types, base64/data, source fields) for secrets, PII, and blocked paths.
  - When privacy triggers on an image, prefers a local vision tier over the default local tier.
- `src/router/config.py`
  - Adds `TierConfig.vision` (default `False`) without breaking existing positional `TierConfig(...)` constructors.
  - Adds `RouterConfig.get_vision_tier()`, with explicit `vision: true` first and a model-name fallback (`vl` / `vision`) for existing configurations.
- `src/router/policy/multimodal.py`
  - New `MultimodalPolicy` runs immediately after privacy and before sticky/ranker logic.
  - Routes image requests to the configured vision tier.
  - Rejects an explicit pin to a non-vision model with a clear error.
  - Fails clearly when an image is present but no vision tier is configured.
- `src/router/policy/chain.py`
  - Chain is now: `Privacy -> Multimodal -> Complexity guard -> Sticky -> Bandit (shadow) -> Ranker -> Complexity -> Rules -> Fallback`.
- `config.yaml`
  - `local-small` (`qwen3-vl:4b`) now has `vision: true`.

**Benchmark evidence:** MM-01, MM-02, and MM-03 all routed to `local-small` via `source=multimodal`; all three returned a provider response. MM-01 and MM-02 hit the harness's `max_tokens=96` limit and were marked `truncated`; MM-03 completed with `finish_reason=stop`.

### P0-2: Deterministic capability policies were dead while the ranker loaded

**Root cause:** the ranker returned a decision for nearly every request, so the deterministic complexity/rules policies behind it almost never ran. The ranker under-routed systems/math cases and over-routed simple cases.

**Changes:**
- `src/router/policy/guards.py`
  - New `ComplexityGuardPolicy` runs before sticky/ranker policies.
  - Routes high-confidence systems/formal-reasoning signals to `local-large`.
  - Routes explicit simple cues and arithmetic to `local-tiny`, including padded prompts.
  - Routes small single-function fixes to `local-tiny`.
  - Routes single-file programming tasks (functions, regex, unit tests, parsers, SQL/JSON) to `local-small`.
  - Preserves explicit concrete model pins.
  - Uses `routing.tools_tier` / `routing.long_context_tier` when configured.
- `src/router/policy/complexity.py`
  - Removed standalone `architecture` as a complexity trigger; technical architecture now requires a qualified phrase.
- `config.yaml`
  - Ranker is disabled for the live route decision (`ranker.enabled: false`) because the existing artifact is miscalibrated.
  - Bandit remains enabled in shadow mode only; it does not change served routes.

**Benchmark evidence:** 27/32 routes were selected by `complexity-guard`. The previously under-routed systems/math cases (SYS-01..07, MAT-01..05, ADV-03) moved to `local-large`; the previously over-routed simple/medium cases (SYN-02, SYN-03, SYN-04, SYN-05, SYN-06, ADV-05, ADV-08) moved to `local-tiny` or `local-small`.

### P0-3: Miscalibrated ranker artifact

**Root cause:** the ranker artifact predicted very high sufficiency for `local-tiny` and low sufficiency for `local-small`, producing systematic under-routing and unreachable `local-small`.

**Changes:**
- `config.yaml`: `ranker.enabled` changed from `true` to `false`.
- The ranker implementation and artifact are left in place for future recalibration; the guardrail policy still runs before the ranker if it is re-enabled.
- `audit_router_benchmark.py` now records baseline vs post-P0 comparisons, including multimodal transport success and route-source changes.

## Before/After Benchmark Detail

### Route sources

| Source | Baseline | Post-P0 |
|---|---:|---:|
| `ranker` | 30 | 0 |
| `complexity-guard` | 0 | 27 |
| `multimodal` | 0 | 3 |
| `privacy` | 2 | 2 |

### Output status

| Status | Baseline | Post-P0 |
|---|---:|---:|
| `ok` | 8 | 11 |
| `truncated` | 21 | 21 |
| `error` | 3 | 0 |

The harness requests `max_tokens=96`, so truncation remains common. Truncation is treated as a successful provider response in the multimodal pass metric, but it is not a measure of answer completeness.

### Latency

| Metric | Baseline | Post-P0 |
|---|---:|---:|
| Classifier p50 | 2.201 ms | 0.154 ms |
| Classifier p95 | 3.020 ms | 2.273 ms |
| Classifier max | 4.617 ms | 2.470 ms |
| End-to-end p50 | 781.676 ms | 5457.508 ms |
| End-to-end p95 | 8197.793 ms | 16718.800 ms |
| End-to-end max | 8242.318 ms | 22841.236 ms |

Post-P0 end-to-end latency by routed tier:

| Tier | n | p50 | p95 | max |
|---|---:|---:|---:|---:|
| `local-tiny` | 12 | 389.435 ms | 7549.179 ms | 7549.179 ms |
| `local-small` | 7 | 4889.128 ms | 16718.800 ms | 16718.800 ms |
| `local-large` | 13 | 5525.128 ms | 22841.236 ms | 22841.236 ms |

The higher end-to-end latency is consistent with routing more requests to the 4B/8B models instead of the 1.5B model. Classifier overhead itself decreased.

### Per-tier routing quality

| Tier | Support | Predicted | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| `local-tiny` | 12 | 12 | 1.0 | 1.0 | 1.0 |
| `local-small` | 7 | 7 | 1.0 | 1.0 | 1.0 |
| `local-large` | 13 | 13 | 1.0 | 1.0 | 1.0 |

## Verification

- Live router restarted with the updated `config.yaml`; `/healthz` and `/ready` both returned `200`.
- `uv run ruff check .` passed.
- `uv run pytest -q` passed.
- Added 11 regression tests in `tests/unit/test_p0_guards.py` covering:
  - image feature extraction
  - image/attachment privacy scanning
  - privacy + image routing to a local vision tier
  - multimodal auto-routing, pinned non-vision rejection, and no-vision failure
  - child-metaphor non-escalation
  - distributed-systems escalation
  - padded arithmetic staying tiny
  - regex task routing to medium
  - explicit model pins being respected
- Benchmark run wrote 32 decisions to `router.db` (`135 -> 167` rows).
- HTTP `x-router-decision` header matched the in-process decision for all 32 cases.

## Remaining Risks and Follow-ups

1. **The 100% result is rubric alignment, not external answer-quality validation.** The expected tiers are auditor judgments. A holdout set or human/model quality scoring is still needed.
2. **The ranker is disabled, not recalibrated.** Re-enabling it should require a fresh calibration run, threshold analysis, and comparison against the guardrail-only baseline.
3. **Guardrails are heuristic.** They are deliberately conservative and covered by the known adversarial cases, but new prompt shapes could still bypass them. Add new regressions when failures are found.
4. **Truncation hides answer completeness.** `max_tokens=96` caused 21 truncated responses. Increase the cap for a quality-oriented run, or evaluate truncation separately.
5. **End-to-end latency increased.** This is an expected cost of routing more work to larger models. If latency matters more than rubric accuracy, tune guardrails or introduce a latency-aware cost objective.
6. **Bandit remains shadow-only.** It records recommendations but does not affect served routes.

## Reproduction

```bash
cd /home/alans/Projects/allm-router

uv run ruff check .
uv run pytest -q

# Restart the live router after config/code changes
kill "$(cat /tmp/opencode/allm-router-serve.pid)" 2>/dev/null || true
nohup uv run router serve --config config.yaml \
  > /tmp/opencode/allm-router-serve.log 2>&1 &
echo $! > /tmp/opencode/allm-router-serve.pid

curl -sS http://127.0.0.1:8080/healthz
curl -sS http://127.0.0.1:8080/ready

uv run python audit_router_benchmark.py
```

The harness preserves the original baseline in `router_benchmark_results_baseline.json` and writes the post-P0 comparison into `router_benchmark_results.json`.
