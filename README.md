# allm-router

A step-aware LLM router proxy for coding agents: a local OpenAI- and
Anthropic-compatible proxy that picks between model tiers with explainable
rules and writes every decision to SQLite.

## What it is

- Accepts `POST /v1/chat/completions` (normal and streaming, OpenAI
  compatible) and `POST /v1/messages` (Anthropic compatible), plus
  `GET /v1/models`.
- Picks a tier with simple, explainable rules (long prompts or tool calls go
  to the bigger tier; sessions stay sticky on one model unless the context
  escalates).
- Logs one decision row per request: time, model, rule, reason, tokens,
  latency, estimated cost.

## How to run it

```bash
uv sync                                        # install into .venv
cp config.example.yaml config.yaml             # adjust model names
uv run router serve                            # starts the proxy on 127.0.0.1:8000
uv run router log                              # print the last 20 decisions
```

Point your agent at the base URL: Aider with `--openai-api-base
http://127.0.0.1:8000/v1`, Claude Code with `ANTHROPIC_BASE_URL=http://127.0.0.1:8000`.
See `integrations/` for details.

## What it does **not** do yet

- No privacy floor yet (no secret/PII detection — arrives in Phase 2, so do
  not proxy prompts you would not send to the configured models).
- No learning, no model profiling, no hosted tiers billed, no UI.

Licence: Apache-2.0. See `docs/PLAN.md` for the roadmap and `docs/decisions/`
for design rationale.
