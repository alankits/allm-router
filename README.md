# allm-router

A step-aware LLM router proxy for coding agents. Exposes OpenAI- and Anthropic-compatible endpoints, routes requests across model tiers with an explainable policy chain, enforces a privacy floor, and logs every decision to SQLite.

## What it does

- **Compatible APIs**: `POST /v1/chat/completions` (OpenAI, streaming + non-streaming), `POST /v1/messages` (Anthropic, streaming + non-streaming), `GET /v1/models`.
- **Explainable policy chain**: `Privacy -> Sticky -> Bandit(shadow) -> Ranker -> Complexity -> Rules -> Fallback` (first non-`None` decision wins).
- **Privacy floor**: detects secrets/PII/blocked paths and forces local-tier routing; fails closed if no local tier is configured.
- **Session sticky routing**: keeps a session on the same model for prompt-cache locality unless context escalates.
- **Decision audit log**: SQLite row per request with model, tier, source, reason, privacy hit, tokens, latency, and estimated cost.
- **Dashboard**: `/` and `/dashboard` show recent decisions and a prompt playground. `/healthz` and `/ready` support deployment checks.
- **Eval tooling**: offline ranker training/reporting in `eval/` (cost/quality tradeoffs vs baselines).

## Architecture

```mermaid
flowchart LR
    A[Client\nAider / Claude Code / OpenAI SDK] --> B[FastAPI API\nOpenAI or Anthropic]
    B --> C[Normalize to CanonicalRequest]
    C --> D[Step Features]
    D --> E[Privacy Floor\nsecrets/PII/path/session]
    E --> F[Policy Chain]
    F --> F1[Sticky]
    F1 --> F2[Bandit shadow]
    F2 --> F3[Ranker]
    F3 --> F4[Complexity]
    F4 --> F5[Rules]
    F5 --> F6[Fallback]
    F --> G[Tier Adapter\nOpenAI-compatible backend]
    G --> H[Upstream Model]
    G --> I[SQLite Decision Log]
    G --> J[Response + x-router-decision]
```

## Quickstart

```bash
uv sync
cp config.example.yaml config.yaml   # adjust tiers/models for your backends
uv run router serve --config config.yaml
```

Default config example binds `127.0.0.1:8000`. Your local `config.yaml` may differ (for example `8080`).

Check health:

```bash
curl http://127.0.0.1:8000/healthz
curl http://127.0.0.1:8000/ready
```

## Use with coding agents

OpenAI-compatible client / Aider:

```bash
aider --openai-api-base http://127.0.0.1:8000/v1 --model auto
```

Claude Code:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 claude
```

Direct API call:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Write a Python palindrome function"}]}'
```

## Docker

```bash
docker compose up --build
```

- Router: `http://localhost:8000`
- Optional Ollama profile: `docker compose --profile ollama up --build`
- Mount custom config: uncomment `./config.yaml:/app/config.yaml:ro` in `docker-compose.yml`.
- Data persists in `router_data` volume (`/data/router.db`).

## Configuration

- `config.example.yaml` is the tracked template; copy to `config.yaml`.
- Env overrides: `ROUTER_HOST`, `ROUTER_PORT`, `ROUTER_DB_PATH`, `ROUTER_RANKER_THRESHOLD`.
- Optional API auth: set `server.api_key_env` (or `ROUTER_API_KEY`) to require `Authorization: Bearer ...` / `x-api-key` on non-health endpoints.
- Never commit `.env` or real API keys.

## Evaluation (offline, estimated)

From `eval/reports/report.md` (TwinRouterBench static, 970 steps, 5-fold grouped CV; costs are configured estimates, not bills):

| Policy | Accuracy | Under-routing | Avg cost | Savings vs always-frontier |
|---|---:|---:|---:|---:|
| always-frontier | 0.175 | 0.000 | 45.00 | +0.000 |
| always-cheapest | 0.710 | 0.290 | 1.00 | +0.978 |
| step-aware-ranker@τ=0.7 | 0.779 | 0.090 | 11.58 | +0.743 |

Interpretation: at τ=0.7, the ranker keeps under-routing low while estimating ~74% cost reduction vs always-frontier on this benchmark.

Regenerate report:

```bash
PYTHONPATH=. uv run python -m eval.offline_eval --save-model eval/reports/ranker.pkl
```

## Development

```bash
uv sync --group eval
uv run ruff check .
uv run pytest -q
```

## Current limitations

- Ranker quality depends on training data and model artifact; validate before enabling in production.
- Bandit is shadow by default; it records recommendations but does not control live routing.
- Privacy detection is heuristic (regex/path rules), not a formal DLP guarantee.
- SQLite is single-node; use external DB/migration strategy for multi-instance deployments.

License: Apache-2.0. See `docs/PLAN.md` and `docs/decisions/` for design rationale.# allm-router
