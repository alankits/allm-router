# 0003 — Provider-call layer: our own thin OpenAI-compatible adapter

Status: accepted (2026-10-23). Supersedes the plan's default of the LiteLLM SDK.

## Context

In Phase 0 every backend speaks OpenAI-compatible HTTP (Ollama's `/v1`). The proxy
forwards JSON and SSE and must not drop or alter fields. Constraints: solo student, ₹0,
must be explainable line by line; supply-chain risk must be kept small.

## Options

| Option | How it works | Pros | Cons | Cost | Licence | Maturity / maintenance |
|---|---|---|---|---|---|---|
| LiteLLM SDK 1.106.2 | Unified client translating to 100+ providers | Translation; price tables | 22 required deps (boto3, tokenizers, huggingface-hub, ...); 111 releases in 90 days; pins `openai<3.0.0`; PyPI 1.82.7/1.82.8 were malicious (March 2026); hides what is sent | Free | MIT | Very active, high churn |
| `openai` SDK 3.36.1 → Ollama `/v1` | Official typed client | Well maintained | Parses and re-serialises, so a proxy can lose fields; an SDK layer we don't need | Free | Apache-2.0 | Very active |
| any-llm-sdk 1.39.0 (Mozilla.ai) | Lighter unified client | Fewer deps than LiteLLM | Pulls both openai and anthropic SDKs; less proven | Free | Apache-2.0 | Active |
| **Build it ourselves** | Thin adapter over an async HTTP client | Byte-faithful passthrough; ~100 explainable lines; no provider SDKs | We own retries, backoff and cost maths; no Anthropic translation | Free | — | Ours |

## Criteria and weights

Fits free + solo (30%), simplicity / learning value (20%), correctness / robustness (20%),
ecosystem & maintenance (15%), lock-in / reversibility (15%).

## Evidence (checked 2026-10-23)

- PyPI JSON API: litellm 1.106.2 `requires_dist` (core deps, `openai<3.0.0,>=2.20.0`),
  release count; openai 3.36.1 (depends on `httpx2`); any-llm-sdk 1.39.0.
- LiteLLM compromise: https://securitylabs.datadoghq.com/articles/litellm-compromised-pypi-teampcp-supply-chain-campaign/
- Ollama OpenAI compatibility (streaming, tools, `stream_options.include_usage`;
  `tool_choice` unsupported): https://docs.ollama.com/api/openai-compatibility

## Decision

Build a thin OpenAI-compatible adapter. **The HTTP client is hidden behind the adapter**
(one module), so httpx 0.28.1 (no stable release since 2024-12) vs httpx2 2.16.0
(Pydantic-maintained fork, used by the openai SDK) is a one-file change. That choice is
made at step 0.9 with evidence. Cost comes from the config price table.

It beats LiteLLM on supply-chain risk, explainability and fidelity; the openai SDK on
fidelity for a proxy; any-llm on dependencies.

## Trade-offs we accept

We write retries/backoff ourselves; only OpenAI-compatible backends are supported.

## Reversal trigger

Phase 1 needs Anthropic↔OpenAI translation for a backend that is not OpenAI-compatible.
Then re-score LiteLLM (exact pinned version with hashes) vs any-llm vs a hand-written
translator in a new ADR.
