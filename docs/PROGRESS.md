# PROGRESS

Updated 2026-10-27.

## Done

### Phase 0 — v0.1.0 (tagged)

- Repo scaffold: hatchling + src layout (`allm-router` → `router`), Apache-2.0,
  uv-locked deps, ruff + pytest config, GitHub Actions CI (Python 3.12 + 3.14).
- Core types (`core/types.py`): CanonicalRequest, Decision, Adapter protocol.
- OpenAI normalisation with round-trip acceptance tests (tool calls, multicast
  content, strict agent fields preserved verbatim).
- FakeAdapter + thin OpenAI-compatible adapter over httpx (ADR 0003; httpx
  chosen at step 0.9: stable, ubiquitous; swap is one file if httpx2 wins).
- Policy chain: rules → fallback (tools/long context → larger tier, explicit
  requests honoured, alias `auto`).
- SQLite decision log (`store/schema.sql`): one row per request with features
  snapshot, usage, cost, latency, error; no prompt text stored.
- API: `POST /v1/chat/completions` (non-stream + SSE byte-faithful passthrough),
  `GET /v1/models` (auto alias + configured models), `GET /docs` (FastAPI), and
  the `x-router-decision` card header.
- CLI: `router serve`, `router log`, `router doctor`.
- Contract tests with recorded OpenAI shapes; e2e against real Ollama (skipped
  automatically when Ollama is off).
- Async tests proven via anyio's bundled pytest plugin (ADR 0001 follow-up).

### Phase 1 — v0.2 features implemented

- Sticky sessions: `core/session.py` (header first, content hash fallback, no
  prompt text stored) + `policy/sticky.py`. Acceptance behaviour tested: a
  20-request session stays on one model; an escalating context switches exactly
  once and re-stickies on the new model. Chain is now sticky → rules → fallback.
- Anthropic `/v1/messages` (+ `/v1/messages/count_tokens` estimate): system as
  string or blocks, tool_use/tool_result blocks, streaming in the strict
  Anthropic event grammar including streamed tool-call args
  (`AnthropicStreamBuilder` in `core/translate.py`).
- Format translation (ADR 0006): hand-written through the canonical type,
  no new dependencies; contract tests keep tool ids and arguments intact both
  ways.
- Integration guides in `integrations/` (Aider, Claude Code, OpenCode).

## Where we left off

All Phase 0/1 code and tests are on `main`; `v0.1.0` is tagged. Next steps per
PLAN section 8:

- [ ] Manual gates, not automatable here: run Aider and Claude Code through the
      proxy (`integrations/`) for a real multi-step task; record real Ollama
      stream fixtures if the fake shapes drift from observed ones.
- [ ] Claims check (PLAN section 15): after the manual gates, "works with
      Aider/Claude Code/OpenCode" names the versions you tested.
- Phase 2 next: step features (`features/step.py`), privacy floor
  (`privacy/`) with fail-closed behaviour, incremental scanning, `router log
  --session` (already partially supported: `--session` exists).

## Verification status

- `ruff check` clean.
- `pytest` 59 unit/contract tests pass offline; 2 e2e tests pass against the
  local Ollama daemon (skipped if Ollama is unavailable).
- Not yet done: live test of `pip-audit`; the Phase 0 "Aider made an edit
  through the proxy" manual gate.
