# PROGRESS

Updated 2026-10-28.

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

### Phase 2 — v0.3 features implemented

- Step features (`features/step.py`):
  - Turn index and session step index tracking (`turn_index`, `step_index`, `requests_since_switch`).
  - Tool calls accounting (`n_tool_calls`, `total_tool_calls`).
  - Tool errors in the last 3 steps (`tool_errors_last_3` via explicit error flags and regex patterns).
  - Stall detection via repeated identical tool calls (`repeated_tool_call`).
  - Test-output failure markers in latest tool result (`test_failure_markers` via pytest/traceback/assertion patterns).
  - Prompt chars and context token estimation (`context_tokens`).
  - Latest user message length (`latest_user_message_length`).
  - Share of code in latest message (`code_ratio` with fast-path bounds).
  - Number of distinct files referenced across conversation (`distinct_files`).
- Privacy floor (`privacy/`):
  - Secret detectors: OpenAI keys, Anthropic keys, GitHub tokens, AWS access/secret keys, Slack tokens, Stripe keys, private key blocks, `.env`-style variable assignments, Bearer tokens.
  - PII detectors: Email addresses, Indian phone numbers, US/international phone numbers, Indian PAN cards, Indian Aadhaar cards, US SSNs, credit card numbers.
  - Path rules from config: configurable glob rules (`secrets/**`, `*.pem`, `*.key`, `.env*`, `*id_rsa*`).
  - Request headers: `x-router-private`, `x-private`, `x-private-session` mark sessions private.
  - Fail-closed behavior: private requests are forced to the local tier with `source="privacy"`. If the local adapter fails, an error response is returned and the cloud adapter is never called.
  - Incremental scanning: message hashes are cached per session to skip already-scanned messages in long contexts.
- Decision cards and logging:
  - Policy chain order updated: `privacy` → `sticky` → `rules` → `fallback`.
  - SQLite decisions table records `step_index` and `privacy_hit`.
  - `router log --session <id>` displays `step` index, `priv` flag, and full decision cards.
- Acceptance tests (PLAN section 9):
  - 5 golden transcript tests asserting exact feature dictionaries.
  - Privacy benchmark suite with >100 labelled test cases: 100% recall on secrets, low FPR on clean code (<5%).
  - Fail-closed test verifying cloud adapter is never called on private requests when local is down.
  - Performance benchmark: features + privacy add ~8 ms median for a 32K-token context (meeting the <10 ms target).

### Phase 3 — v0.4 offline evaluation and cold-start ranker (PLAN section 10)

- Dataset loaders (`eval/datasets/`):
  - TwinRouterBench static track (970 router-visible step prefixes, verified
    tier 0-3 labels, Apache-2.0): HF parquet table with JSON-string columns and
    the raw `question_bank.jsonl`, plus a `file://`-friendly local/URL loader.
  - Downloads cached outside the repo (`~/.cache/allm-router/eval`, override
    with `$ROUTER_EVAL_CACHE`); records parsed into a shared `RouteRecord` with
    validated tier labels; trajectory group = `task_id`, else the id prefix
    before the last `__`, else per-row (documented fallback).
- Live feature parity (`eval/features.py`): every record is converted through
  the router's own `from_openai` + `step_features`, so offline features equal
  what the live router computes. Two feature sets for the key ablation:
  prompt-only (7 features) vs step-aware (15 features, adds session/step
  signals: step index, tool churn, tool errors, stalls, test failures, files).
- Baselines (`eval/baselines.py`): always-frontier, always-cheapest, seeded
  random, and the Phase 0 rules in tier space.
- Ranker (`eval/ranker.py`): deterministic LightGBM (fixed seed,
  `deterministic=True`, no bagging) over benchmark tier labels 0-3.
  - Decision rule: cheapest tier whose predicted sufficiency P(label ≤ t)
    clears τ (τ = the user's quality-vs-cost dial, config `ranker.threshold`).
  - Serving artifact (`src/router/policy/ranker.py`): the booster's
    `dump_model()` dict + a small pure-Python tree interpreter — **no LightGBM
    at serve time**; missing/broken artifact returns None and the chain falls
    through to rules/fallback. Eval-side predictions go through the same
    `TreeScorer`, so offline metrics cannot drift from served behaviour.
- Evaluation driver (`eval/offline_eval.py`):
  - 5-fold grouped CV by trajectory (hash-folded, deterministic; leakage
    asserted inside every fold), leave-one-benchmark-out (`--lobo`), τ sweep.
  - Metrics (`eval/metrics.py`): accuracy, under-routing rate, over-routing
    rate, avg cost, savings vs always-frontier (under-routing always reported
    next to savings, per PLAN section 10).
  - Reproducible report written to `eval/reports/` (JSON + Markdown). Re-runs
    give byte-identical numbers except `generated_at`.
- Config wiring: `ranker:` section (`enabled`, `model_path`, `threshold`,
  `tier_map` benchmark tiers → config tiers); chain order is now
  `privacy` → `sticky` → `ranker` (when enabled and loadable) → `rules` →
  `fallback`.
- Dependency hygiene: LightGBM/pandas/pyarrow live in an `eval` dependency
  group only (`uv sync --group eval`); runtime deps unchanged; CI installs the
  group; `eval/reports/*` is gitignored (generated output).

### First real report (TwinRouterBench static track) [OFFLINE]

970 steps, 5-fold grouped CV, tier costs {0: 1, 1: 3, 2: 12, 3: 45}:

| policy | accuracy | under | over | savings vs always-frontier |
| --- | --- | --- | --- | --- |
| phase0-rules | 0.661 | 0.214 | 0.125 | +0.805 |
| step-aware-ranker@τ=0.5 | 0.778 | 0.117 | 0.105 | +0.776 |
| step-aware-ranker@τ=0.7 | 0.779 | 0.090 | 0.131 | +0.743 |
| prompt-only-ranker@τ=0.7 | 0.769 | 0.097 | 0.134 | +0.745 |

- The step-aware ranker beats both the prompt-only ablation (accuracy and
  under-routing at every τ) and the Phase 0 rules on under-routing (0.090 vs
  0.214 at τ=0.7); savings are close to rules at matched-or-lower cost.
- Leave-one-benchmark-out exposes distribution shift honestly: mtrag/qmsum
  route near-oracle, but swebench under-routes at 0.637 when it is the held-out
  benchmark — the go/no-go comparison against our own logged steps is pending.

### Phase 4 — Outcome-based learning, in simulation (PLAN section 11)

- Signals and reward (`src/router/outcomes/`):
  - `signals.py`: heuristics detecting tool errors in last 3 steps, test failure tracebacks, stall repeats, user correction messages, and passing verification markers.
  - `reward.py`: `success - λ * normalized_cost` per step, with exponential-decay credit assignment over recent steps.
- Contextual bandit policy (`src/router/policy/bandit.py`):
  - LinUCB and Thompson Sampling models operating over tier spaces.
  - Safety rules implemented:
    - Downward exploration restricted to at most 1 tier down from ranker choice.
    - Downward exploration strictly prohibited during high-risk steps (tool errors, stalls, test failures).
    - Exploration capped by rate parameter (default 5%).
    - Upward escalation always permitted.
    - Zero exploration (`alpha=0.0`, `exploration_rate=0.0`) strictly recovers the ranker's recommendation.
  - Shadow learning mode (release default): evaluates and logs bandit recommendation into `shadow_bandit` without altering served models.
- Outcome persistence and feedback:
  - SQLite `outcomes` table recording individual signals and explicit ratings.
  - CLI `router feedback <session> good|bad` for human-in-the-loop signal reinforcement.
- Simulation replay suite (`eval/simulate.py`):
  - Learning curves across synthetic and benchmark trajectory replays.
  - Domain adaptation under distribution shift.
  - Robustness evaluation across reward noise rates (0%, 10%, 20%, 30%).
- Developer Experience & UI (Phase 6):
  - Web dashboard served at `GET /dashboard` displaying live decisions, tokens, costs, privacy hits, and shadow bandit logs.
  - CLI commands `router init` and `router replay`.
  - Documentation: `docs/security.md` and `docs/claims.md`.

## Where we left off

All Phase 0, 1, 2, 3, and 4 features are implemented and tested:
- [x] Phase 0: Walking skeleton (v0.1)
- [x] Phase 1: Agent compatibility (v0.2)
- [x] Phase 2: Step features, privacy floor, decision cards (v0.3)
- [x] Phase 3: Offline evaluation + cold-start ranker ([OFFLINE] evidence, `eval/`)
- [x] Phase 4: Outcome-based learning and simulation (`outcomes/`, `policy/bandit.py`, `eval/simulate.py`; PLAN section 11)
- [ ] Phase 5 next: Automated model onboarding from anchor sets (`profiles/`, `router profile add <model>`).

## Verification status

- `ruff check` clean.
- Unit and simulation tests passing for outcomes, contextual bandit, and replay engine.
- Active `config.yaml` configured with 3-tier local hierarchy (`qwen2.5-coder:1.5b` Tier 0, `qwen3-vl:4b` Tier 1, `qwen3:8b` Tier 2).
- `router doctor` passes cleanly against the running Ollama instance.
