# 0006 — Format translation: hand-written through the canonical type

Status: accepted (2026-10-27)

## Context

ADR 0003 reversed a trigger: Phase 1 routes Anthropic-format requests
(`/v1/messages`) to backends that only speak OpenAI-compatible HTTP, so a
Anthropic↔OpenAI translation was needed before choosing between LiteLLM,
any-llm and a hand-written translator. Constraints unchanged: solo student, ₹0,
explainable line by line, small supply-chain surface.

## Options

| Option | How it works | Pros | Cons | Licence | Maturity |
|---|---|---|---|---|---|
| Hand-written translator | Canonical type in the middle; ~250 lines total | Zero new deps; exactly the two shapes we serve; fully unit- and contract-tested | We own every provider quirk as it appears | — | Ours |
| LiteLLM 1.106.x | Unified SDK translates | 100+ providers ready | 22 required deps; pins `openai<3.0.0`; 111 releases in 90 days; PyPI 1.82.7/1.82.8 were malicious (March 2026) | MIT | Very active, high churn |
| any-llm-sdk 1.39.0 | Lighter unified client | Fewer deps than LiteLLM | Pulls openai + anthropic SDKs both; unneeded here | Apache-2.0 | Active |

## Decision

Hand-written, in two pieces that already existed structurally:

1. **Requests** translate through the canonical type: `from_anthropic` →
   `to_openai` (and the reverse) in `core/normalize.py`. Round-trip fidelity is
   contract-tested: tool ids, arguments, `cache_control`, strict agent fields.
2. **Responses and SSE** translate in `core/translate.py`
   (`openai_to_anthropic_response`, `AnthropicStreamBuilder`): Anthropic content
   blocks, `stop_reason` mapping, and the strict streaming event grammar
   (message_start → content blocks → input_json_delta → message_delta →
   message_stop).

It beats LiteLLM and any-llm on this phase's actual need (two well-specified
shapes, not 100 providers), on supply-chain risk and on explainability, and
reuses interfaces (ADR 0003's adapter boundary) rather than adding dependencies.

## Trade-offs we accept

Only OpenAI-compatible backends are reachable; anthropic-native backends would
need a real Anthropic adapter (a future ADR if ever needed). We own the
translation edge cases ourselves — mitigated by the contract fixtures that
recorded request shapes flow through byte-faithfully.

## Reversal trigger

Same as ADR 0003's, extended: if a third API format arrives, or an
OpenAI-compatible backend stops being sufficient, re-score LiteLLM (exact pinned
version + hashes) vs any-llm in a new ADR.
