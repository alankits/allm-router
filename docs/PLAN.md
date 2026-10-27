# LLM Router: Implementation Plan

Oct 22, 2026 · @Alan

## 1. How to use this plan

**Build in eight phases over about 18 weeks at 15–20 hours a week, with a working tool by week 2 and a public release around week 18. Every phase ends with acceptance tests and a gate; don't start the next phase until the gate passes.**

This is longer than the 14 weeks in the earlier roadmap because it now includes agent compatibility, a security review and a release phase, which are where student projects usually slip.

### Working rules

- **Always have something that runs.** Each phase adds to a working proxy; nothing is a big-bang rewrite.
- **Local first.** Ollama is the default model for development, so daily work costs nothing and never hits free-tier limits.
- **Test without the network.** Every adapter has a fake (mock) version, so the test suite runs offline in seconds.
- **Log everything from day one.** Every routing decision is a row in SQLite; that log becomes your training and evaluation data later.
- **Never overclaim.** Every result carries one of the labels below.

### Claim labels (used in every phase)

| Label | Meaning | Example |
| --- | --- | --- |
| **\[OFFLINE\]** | Measured on public, pre-recorded data | "Ranker accuracy on TwinRouterBench static track" |
| **\[SIM\]** | Simulated: replaying logged or public trajectories as if they were live | "Bandit learning curve on replayed trajectories" |
| **\[LIVE-SELF\]** | Live runs that you performed yourself | "Cost on 30 SWE-bench tasks run by me" |
| **\[REAL-USERS\]** | Measured on other people's real usage | "Savings after 1,000 steps across 8 testers" |

Only **\[REAL-USERS\]** results can support "gets cheaper the more you use it" as a product claim.

### Flags (where you need more than a laptop and time)

- **\[PAID\]** — needs paid API calls.
- **\[BIG MACHINE\]** — needs more than a typical laptop (e.g. 120 GB free disk).
- **\[TESTERS\]** — needs outside people.
- **\[SECURITY\]** — needs someone else to review before strangers use it.

## 2. The smallest working version (v0.1) and your first tasks

**v0.1 is an OpenAI-compatible proxy that picks between a local model and one hosted model with a simple rule, and writes every decision to SQLite. It should run within your first two weeks.**

### What v0.1 does

- Accepts `POST /v1/chat/completions` (normal and streaming) exactly like the OpenAI API.
- Chooses between two tiers from a YAML config: **local** (Ollama) and **hosted** (one free-tier model).
- Uses one simple, explainable rule (for example: long prompts or prompts with tool calls go to the hosted tier).
- Forwards the call through a thin OpenAI-compatible adapter (ADR 0003) and returns the answer.
- Writes one row per request: time, chosen model, rule that fired, reason text, tokens, latency, estimated cost.
- Has a CLI: `router serve` and `router log`.

### What v0.1 deliberately leaves out

The Anthropic API, step features, privacy floor, learning, model profiles and any UI. Each arrives in a later phase.

### Your exact first tasks

1. **Set up tools.** Install Python 3.11+, Git and Ollama. Pull one small coding model (around 1.5–3B parameters) and confirm `ollama run` answers.
2. **Create the repository.** Choose a name, add an Apache-2.0 licence (it includes a patent grant), `pyproject.toml`, `ruff` for linting, `pytest`, and a `.gitignore` that excludes `.env` and `*.db`.
3. **Write `config.example.yaml`** with two tiers, each listing a model name, provider, and price per million input/output tokens. Real keys go only in `.env`.
4. **Define the core types** in `core/types.py`: `CanonicalRequest` (messages, tools, stream flag, metadata) and `Decision` (model, tier, rule\_id, reason, confidence).
5. **Write the first test, then the endpoint.** A test that posts to `/v1/chat/completions` with a fake adapter and expects a valid response; then the FastAPI route that makes it pass.
6. **Build the adapter layer.** An `Adapter` interface, a `FakeAdapter` for tests, and an OpenAI-compatible adapter that calls Ollama (ADR 0003).
7. **Add the rule router** in `policy/rules.py`: one rule, one default, and a reason string for each.
8. **Add the decision log** in `store/sqlite.py` with a `decisions` table, and `router log` to print the last 20 rows.
9. **Add streaming** (server-sent events) and a test for it.
10. **Try it for real:** `curl` a request, then point Aider at the proxy's base URL and make one small edit in a test repo.
11. **Add GitHub Actions CI** that runs `ruff` and `pytest` on every push.
12. **Tag `v0.1.0`** and write a five-line README: what it is, how to run it, what it doesn't do yet.

### v0.1 acceptance tests

- `pytest` passes with the network switched off.
- A `curl` request returns an answer from Ollama, and a long prompt goes to the hosted tier.
- Aider completes a small edit through the proxy.
- Every request has exactly one row in `decisions` with a non-empty reason.
- The proxy adds under 50 ms of its own overhead per request (excluding model time) on your laptop (target).

## 3. Architecture

**Every request takes one path: API format → one internal request type → features → privacy floor → policy → adapter → model. Learning and model profiles are plug-ins to the policy, so they can arrive later without changing the rest.**

&#91;embedded content: module map · 10 code modules between the clients and the models · phase tags show when each blue part arrives\]

Read it top to bottom for a request. The two blue boxes on the right are added in Phases 4 and 5; until then the policy uses rules and the ranker only.

### Design decisions that keep this simple

- **One internal request type.** Both API formats are converted into `CanonicalRequest` at the edge, so nothing else in the code knows which API the agent used.
- **The policy is a pure function.** `decide(request, features, profiles) -> Decision`, with no network calls. That makes it easy to test, replay and benchmark offline.
- **Privacy runs before the policy and can't be overridden.** If the privacy floor says "local", no later stage can change it.
- **Sessions are sticky.** Once a session has a model, it keeps it unless the policy sees a clear reason to switch (escalation after errors, or a big jump in difficulty). This protects prompt caches.
- **Adapters hide providers.** A thin in-house adapter speaks the OpenAI-compatible HTTP API and hides the HTTP client, so swapping clients is a one-file change; it adds cost accounting from the config price table and has a fake for tests (ADR 0003). LiteLLM is re-evaluated in Phase 1 only if translation for non-OpenAI-compatible providers is needed.

## 4. Repository structure

**Create the whole folder skeleton on day one, even if most files are empty; it keeps the phases from tangling.** Use a `src/` layout so tests always import the installed package.

```text
llm-router/                      # pick your own name
├── pyproject.toml
├── LICENSE                      # Apache-2.0
├── README.md
├── config.example.yaml          # tiers, models, prices (no keys)
├── .env.example                 # API key names only
├── src/router/
│   ├── cli.py                   # serve, log, replay, eval, profile
│   ├── config.py                # YAML + env loading, price table
│   ├── api/
│   │   ├── app.py               # FastAPI app factory
│   │   ├── openai_routes.py     # /v1/chat/completions, /v1/models   (Phase 0)
│   │   └── anthropic_routes.py  # /v1/messages                        (Phase 1)
│   ├── core/
│   │   ├── types.py             # CanonicalRequest, Decision, Outcome
│   │   ├── normalize.py         # OpenAI / Anthropic <-> canonical
│   │   └── session.py           # session id, sticky model             (Phase 1)
│   ├── adapters/
│   │   ├── base.py              # Adapter protocol
│   │   ├── openai_compat.py     # real calls (ADR 0003)
│   │   ├── fake.py              # deterministic fake for tests
│   │   └── costs.py             # tokens -> estimated cost
│   ├── features/
│   │   ├── step.py              # step and session features            (Phase 2)
│   │   └── text.py              # length, code ratio, optional embedding
│   ├── privacy/
│   │   ├── detectors.py         # secrets, PII, path rules              (Phase 2)
│   │   └── floor.py             # fail-closed decision
│   ├── policy/
│   │   ├── base.py              # Policy protocol: decide()
│   │   ├── rules.py             # Phase 0
│   │   ├── ranker.py            # LightGBM                              (Phase 3)
│   │   ├── bandit.py            # LinUCB / Thompson                     (Phase 4)
│   │   └── chain.py             # privacy -> sticky -> learned -> fallback
│   ├── outcomes/                # signals -> reward                     (Phase 4)
│   ├── profiles/                # anchor sets + ability fit             (Phase 5)
│   └── store/
│       ├── schema.sql
│       └── sqlite.py
├── eval/
│   ├── datasets/                # loaders: TwinRouterBench, RouterBench, SWE-Router
│   ├── baselines.py             # always-frontier, always-cheap, random, rules
│   ├── offline_eval.py          # [OFFLINE] metrics
│   ├── simulate.py              # [SIM] replay for the bandit
│   └── reports/                 # generated results
├── tests/
│   ├── unit/
│   ├── contract/                # recorded OpenAI / Anthropic request and response shapes
│   └── e2e/                     # optional; needs Ollama running
├── integrations/                # aider.md, claude-code.md, opencode.md
├── docs/                        # architecture, privacy, security, claims policy
└── .github/workflows/ci.yml
```

**Rules:** never commit `.env`, `*.db` or downloaded datasets (cache them outside the repo); keep `eval/` separate from `src/` so the installed package stays small.

## 5. Key components and interfaces

**Fix four interfaces early — the request, the decision, the policy and the adapter — and keep them stable. Everything else can change behind them.**

### Core types (`core/types.py`)

```python
@dataclass
class CanonicalRequest:
    messages: list[Message]        # role + content blocks: text, tool_use, tool_result
    tools: list[dict] | None
    stream: bool
    max_tokens: int | None
    session_id: str | None         # from a client header if present, else a hash
    api_format: Literal["openai", "anthropic"]
    requested_model: str           # what the agent asked for, often an alias like "auto"
    metadata: dict

@dataclass
class Decision:
    model: str
    tier: Literal["local", "cheap", "frontier"]
    source: str                    # privacy | sticky | rules | ranker | bandit | fallback
    reason: str                    # one plain sentence a user can read
    confidence: float | None
    features: dict                 # snapshot used, so the decision can be replayed

class Policy(Protocol):
    def decide(self, req: CanonicalRequest, feats: dict, ctx: "Context") -> Decision | None: ...
    # return None to pass the request to the next policy in the chain

class Adapter(Protocol):
    async def complete(self, model: str, req: CanonicalRequest) -> "Response": ...
    def stream(self, model: str, req: CanonicalRequest) -> AsyncIterator["Chunk"]: ...
```

### Components

| Module | Responsibility | Arrives in | How to test it |
| --- | --- | --- | --- |
| `api/` | Accept OpenAI and Anthropic formats; return the same format; stream | Phase 0 (OpenAI), 1 (Anthropic) | Contract tests against recorded request/response shapes |
| `core/normalize` | Convert both formats to and from `CanonicalRequest`, including tool calls | 0, 1 | Round-trip tests: format → canonical → format is unchanged |
| `core/session` | Group requests into sessions; remember the current model | 1 | Unit tests with synthetic sessions |
| `adapters/` | Call OpenAI-compatible models; count tokens and cost; fake for tests | 0 | Fake adapter in all unit tests; one optional e2e with Ollama |
| `features/` | Turn index, tool-call counts, last tool error, repeated identical calls, context size, code ratio | 2 | Golden tests: fixed transcript → expected feature dict |
| `privacy/` | Detect secrets, PII and blocked paths; force local; fail closed | 2 | A labelled set of positive and negative examples; must reach 100% on secrets |
| `policy/chain` | Run privacy → sticky → learned policy → rules → fallback; first non-`None` wins | 0 (rules), 3 (ranker), 4 (bandit) | Table-driven tests: inputs → expected source and tier |
| `store/` | Write decisions and outcomes; no prompt text by default | 0 | Schema migration test; one row per request |
| `eval/` | Load public data; run baselines and policies offline; write reports | 3 | Re-running gives identical numbers (fixed seeds) |
| `outcomes/` | Turn agent signals into a reward | 4 | Unit tests per signal; simulation tests |
| `profiles/` | Run anchors on a model; fit its ability score | 5 | Known-ability synthetic models recover their ability |

### Decision log schema (`store/schema.sql`)

- **decisions:** id, timestamp, session\_id, step\_index, api\_format, chosen\_model, tier, source, reason, confidence, features\_json, privacy\_hit, prompt\_tokens, completion\_tokens, estimated\_cost, latency\_ms, error.
- **outcomes** (Phase 4): decision\_id, signal, value, timestamp.
- **profiles** (Phase 5): model, task\_type, ability, n\_anchors, fitted\_at.

**Privacy default:** store hashes and features, not prompt text. Add an explicit `--log-content` flag for your own debugging only.

## 6. Phase overview

**Phases 0–6 are solo and free; only Phase 7 needs outside testers, paid API calls and a bigger machine.**

&#91;embedded content: 8 phases over about 26 weeks · 3 milestones · all durations are estimates\]

The week-10 go/no-go decides how much of Phases 4 and 5 you build: if the step-aware ranker can't beat simple baselines offline, simplify before adding learning.

| Phase | Goal in one line | Version | Solo + free? |
| --- | --- | --- | --- |
| 0 | Proxy works end to end with rules and a log | v0.1 | Yes |
| 1 | Real agents (Aider, Claude Code, OpenCode) work through it | v0.2 | Yes |
| 2 | Step features, privacy floor, decision cards | v0.3 | Yes |
| 3 | Offline evaluation and a trained cold-start ranker | v0.4 | Yes |
| 4 | Outcome-based learning, proven in simulation only | v0.4.x | Yes |
| 5 | Add a new model from an anchor run | v0.4.x | Mostly (\[PAID\] only for frontier models) |
| 6 | Hardening, security review, packaging, first public release | v0.5 | Needs \[SECURITY\] reviewer |
| 7 | Real-user pilot and live benchmark | v0.6+ | Needs \[TESTERS\], \[PAID\], \[BIG MACHINE\] |

## 7. Phase 0 — Walking skeleton (weeks 1–2, v0.1)

**Goal: a request goes in, a rule picks a model, the answer comes back, and the decision is logged.** The exact task list is in Section 2; this section adds what to watch for.

**Build first:** core types → fake adapter → OpenAI endpoint (non-streaming) → rules → SQLite log → real OpenAI-compatible adapter → streaming.

**Acceptance tests**

- Unit: normalising an OpenAI request and back gives the same JSON.
- Unit: each rule returns the expected tier and a non-empty reason.
- Integration (fake adapter): 100 requests produce 100 decision rows.
- Streaming: chunks arrive in order and the final chunk is well-formed.
- Manual: Aider makes one edit through the proxy using Ollama.

**Dependencies and hardware:** Python 3.12+, uv, FastAPI, Uvicorn, an async HTTP client (httpx or httpx2, chosen at step 0.9), Pydantic, Typer, pytest; Ollama with one small model. A laptop with 8 GB RAM works with a 1.5B model; 16 GB is comfortable.

**Likely failure points**

- **Streaming format mismatches** — agents are strict about server-sent event framing. Copy real chunks from Ollama into a fixture and test against it.
- **Free-tier limits during manual testing** — keep the hosted tier for a few test calls only; Ollama for everything else.
- **Over-building** — no UI, no embeddings, no Anthropic API yet.

**Gate to Phase 1:** all acceptance tests pass in CI, and you've used the proxy for at least one real Aider session without errors.

**Flags:** none. **Claims allowed:** none yet — this phase proves plumbing only.

## 8. Phase 1 — Agent compatibility (weeks 3–5, v0.2)

**Goal: real coding agents run whole tasks through the router, in both API formats, with tool calls and streaming, and stay on one model per session unless there's a reason to switch.** This is the least glamorous phase and the one most likely to slip.

**Build first**

1. **`/v1/models`** listing an `auto` alias plus each configured model, so agents can select `auto`.
2. **Tool calls in the OpenAI path** — pass `tools` and `tool_calls` through untouched; add round-trip tests.
3. **Anthropic `/v1/messages`.** Claude Code connects through `ANTHROPIC_BASE_URL` and needs a gateway exposing [`/v1/messages`, with `/v1/messages/count_tokens` optional, and the `anthropic-version` and `anthropic-beta` headers](https://code.claude.com/docs/en/llm-gateway-protocol.md). Start with text, then `tool_use` / `tool_result` blocks, then streaming events.
4. **Format translation.** When an Anthropic-format request is routed to a non-Anthropic model, convert it. This is ADR 0003's reversal trigger: re-score LiteLLM, any-llm and a hand-written minimal translator in a new ADR before choosing. Treat this as the riskiest task of the phase.
5. **Sessions and stickiness** in `core/session.py`. Claude Code sends an [`x-claude-code-session-id` header](https://code.claude.com/docs/en/llm-gateway-protocol.md); for other clients, hash the first user message plus the system prompt. Keep the session on its current model unless a rule explicitly escalates.
6. **Integration guides** in `integrations/`: Aider (OpenAI-compatible base URL), Claude Code (`ANTHROPIC_BASE_URL`), and OpenCode (custom OpenAI-compatible provider — confirm the current config format in its docs).

**Acceptance tests**

- Contract tests: recorded OpenAI and Anthropic requests (including tool calls and streams) pass through and come back byte-compatible in structure.
- Translation tests: an Anthropic request with two tool calls, converted to OpenAI format and back, keeps every tool ID and argument.
- Stickiness: a 20-request synthetic session stays on one model; an injected "escalate" rule switches it exactly once.
- Manual: Aider completes a 10-step task; one Anthropic-format client completes a 10-step task; 50 consecutive requests with zero format errors.

**Dependencies and hardware:** same as Phase 0, plus each agent installed locally.

**Likely failure points**

- **Small local models are poor at tool use.** An agent may fail because the 1.5B model can't call tools, not because of your code. Test plumbing with a hosted free-tier model, and keep local models for simple steps.
- **Streaming event order in the Anthropic format** is strict. Record real streams into fixtures.
- **Claude Code with Claude models needs a paid Anthropic plan or API key** — test it through Ollama or a free model for plumbing, and mark any Claude-model tests **\[PAID\]**.

**Gate to Phase 2:** two different agents complete multi-step tasks through the proxy, and contract tests cover every message shape you've seen in real logs.

**Flags:** \[PAID\] only if you test with Claude models. **Claims allowed:** "works with Aider / Claude Code / OpenCode" for the versions you tested.

## 9. Phase 2 — Step features, privacy floor, decision cards (weeks 6–7, v0.3)

**Goal: every request carries a feature snapshot of where the agent is in its task, sensitive content can never leave your machine, and every decision is visible to the user.**

**Build first**

1. **Step features** (`features/step.py`), computed from the request alone, no model calls:
   - step index in the session and requests since the last model switch
   - total tool calls; tool errors in the last 3 steps
   - repeated identical tool call (a stall signal)
   - test-output markers in the latest tool result (failed tests, tracebacks)
   - context size in tokens; latest user message length; share of code in the latest message
   - number of distinct files mentioned so far
2. **Privacy floor** (`privacy/`):
   - secret detectors (API-key patterns, private keys, `.env`-style lines) — start with regexes, optionally add the `detect-secrets` library
   - PII detectors (emails, phone numbers including Indian formats, ID-number patterns)
   - path rules from config (for example `secrets/**`, `*.pem`)
   - a request header that marks a session private
   - **fail closed:** if the local model is down, return an error; never fall back to the cloud
3. **Decision cards:** an `x-router-decision` response header (model, tier, source, reason) and `router log --session <id>` to print a session's decisions.
4. **Incremental scanning:** scan only new messages per session, so long contexts stay fast.

**Acceptance tests**

- Golden tests: five recorded transcripts produce exactly the expected feature dictionaries.
- Privacy set: at least 100 labelled positives and negatives you write yourself. Secrets recall must be 100%; record the false-positive rate.
- Fail-closed: with the local adapter down, a private request returns an error and the cloud fake is never called.
- Performance (target): features + privacy add under 10 ms median for a 32K-token context.

**Dependencies and hardware:** no new hardware. Optional: `detect-secrets`; Microsoft Presidio only if regexes prove too weak (it's heavier).

**Likely failure points**

- **False positives** (hashes and base64 look like keys) sending too much to the local model. Track the rate and add allow-lists.
- **Features that leak future information** — a feature must use only what the router sees at that step, or offline results will be inflated in Phase 3.
- **Slow scans** on very long contexts if you re-scan everything each step.

**Gate to Phase 3:** all requests log a complete feature snapshot, the privacy suite is green, and you have at least 200 logged steps from your own real use **\[LIVE-SELF\]**.

**Flags:** the privacy floor needs a **\[SECURITY\]** review before you advertise it (Phase 6). **Claims allowed:** "privacy rules with fail-closed behaviour, tested on N labelled cases" — not "guaranteed private".

## 10. Phase 3 — Offline evaluation and cold-start ranker (weeks 8–10, v0.4)

**Goal: prove on public step-level data that step-aware routing beats simple baselines, then use that ranker as the router's default brain. This phase ends with the go/no-go decision.**

### Data you'll use (all free)

| Dataset | What it contains | Use it for |
| --- | --- | --- |
| TwinRouterBench static track ([repo](https://github.com/CommonstackAI/TwinRouterBench), [HF copy](https://huggingface.co/datasets/Amorph/TwinRouterBench)) | [970 router-visible step prefixes from 520 trajectories, each labelled with a verified tier 0–3; Apache-2.0](https://arxiv.org/pdf/2605.18859) | Main training and evaluation set for step-level routing |
| [RouterBench](https://huggingface.co/datasets/withmartian/routerbench) | [30,000+ prompts with responses, cost and correctness from 11 LLMs](https://huggingface.co/datasets/withmartian/routerbench/blob/main/README.md) | Prompt-level difficulty signal; sanity checks |
| SWE-Router trajectories ([paper](https://arxiv.org/abs/2607.00053)) | A released multi-LLM coding-agent trajectory dataset | Phase 4 simulation; check the paper for the download link |

### Build first

1. **Dataset loaders** in `eval/datasets/`, caching downloads outside the repo.
2. **Run your own `features/` code on each benchmark prefix**, so offline features match what the live router computes.
3. **A tier map** in config from benchmark tiers 0–3 to your local / cheap / frontier tiers.
4. **Baselines:** always-frontier, always-cheapest, random at matched cost, your Phase 0 rules, and a *prompt-only* ranker without step features (the key ablation).
5. **The ranker:** LightGBM multiclass on step + text features. Decision rule: pick the cheapest tier whose predicted probability of being sufficient is at least a threshold τ. τ becomes the user's quality-versus-cost dial and produces the reason sentence.
6. **Grouped cross-validation** by trajectory (no steps from the same task in both train and test), plus leave-one-benchmark-out.
7. **Metrics:** the benchmark's own `twinrouterbench static metrics` command, plus your under-routing rate (picked too weak a tier), over-routing rate (wasted cost) and estimated savings versus always-frontier.
8. **One reproducible report script** writing to `eval/reports/`.

### Acceptance tests

- Re-running the report gives identical numbers (fixed seeds, pinned data version).
- A leakage test confirms no trajectory appears in both train and test folds.
- The ablation table shows prompt-only versus step-aware results side by side.

**Dependencies and hardware:** pandas, LightGBM, scikit-learn; optional sentence-transformers on CPU. A normal laptop is enough; no GPU needed.

### Likely failure points

- **Small data (970 rows):** easy to overfit. Keep the model shallow and report variance across folds.
- **Under-routing hides in averages:** a router can look cheap by quietly picking weak models. Always report under-routing alongside savings.
- **Benchmark mismatch:** public tasks differ from your own agent traffic; compare against your 200+ logged steps from Phase 2 qualitatively.

### Go/no-go gate (end of week 10)

- **Go:** the step-aware ranker beats both the rules and the prompt-only ranker on savings **at equal or lower under-routing**. Make it the default policy and continue to Phase 4.
- **No-go:** ship v0.4 as a rules + features + privacy router (still useful), publish the negative result honestly, and treat learning as a research add-on rather than the headline.

**Flags:** none. **Claims allowed:** **\[OFFLINE\]** only — for example "on the TwinRouterBench static track, X% estimated savings at Y% under-routing".

## 11. Phase 4 — Outcome-based learning, in simulation (weeks 11–13)

**Goal: build the learning loop and prove it works in simulation, while shipping it in "shadow" mode so it never changes a real user's routing until real-user evidence exists.**

### Build first

1. **Signals** (`outcomes/signals.py`), all readable from later requests in the same session, so no agent cooperation is needed:
   - the next step contains a tool error or failing test after this step (bad)
   - repeated identical tool calls follow (stall, bad)
   - the session later shows passing-test markers (good)
   - the user's next message looks like a correction or revert request (bad; heuristic)
   - an explicit `router feedback <session> good|bad` command (strong signal)
2. **Reward** (`outcomes/reward.py`): success minus λ × cost, with simple credit assignment — a session outcome is shared across its last few steps.
3. **Bandit policy** (`policy/bandit.py`): LinUCB or Thompson sampling over tiers, using the same features as the ranker, with the ranker's prediction as the starting point.
4. **Safety rules:** explore only one tier *down* from the ranker's choice, only on low-risk steps (no recent errors), at a capped rate (for example 5%); escalation is always allowed.
5. **Shadow learning mode (the release default):** the bandit records what it *would* choose next to what the ranker chose, but the ranker decides.
6. **Simulator** (`eval/simulate.py`): replay steps whose outcomes are known — TwinRouterBench tier labels act as an oracle (a tier at or above the label counts as success); SWE-Router trajectories add multi-model coding runs.

### Experiments to run

- **Learning curve:** cumulative savings and under-routing over simulated steps, bandit versus fixed ranker.
- **Distribution shift:** train the ranker on some benchmarks, simulate a "user" on another, and check whether the bandit adapts. This is the experiment that shows why online learning matters.
- **Signal noise:** randomly flip 10–30% of rewards and check how fast performance degrades.

### Acceptance tests

- With exploration set to zero, the bandit's choices equal the ranker's (sanity check).
- Simulation results are reproducible with fixed seeds.
- In simulation, under-routing never exceeds the ranker's by more than a margin you set in advance.
- Shadow mode writes both choices to the log and never changes the served model.

**Dependencies and hardware:** NumPy only; a laptop is enough.

### Likely failure points

- **Oracle labels are optimistic** — real signals are noisier than benchmark labels, so simulated gains are an upper bound.
- **Delayed and sparse rewards** — many sessions never show a clear outcome.
- **Exploration hurting users** — which is why shadow mode is the default until Phase 7.

**Gate to Phase 5:** in simulation, the bandit beats the fixed ranker under distribution shift without raising under-routing beyond your margin, and shadow mode is in place.

**Flags:** none for building; real validation needs \[TESTERS\] (Phase 7). **Claims allowed:** **\[SIM\]** only — "in simulation on replayed trajectories". Do **not** claim "learns from your usage" yet.

## 12. Phase 5 — New-model onboarding (weeks 14–15)

**Goal: `router profile add <model>` runs a new model on a fixed anchor set, fits its ability score, and makes it routable immediately — no ranker retraining.**

### Build first

1. **Anchor sets** (`profiles/anchors/`, 150–300 prompts, each with an *automatic* grader), split by task type:
   - small code edits and code questions with checkable answers (from RouterBench's coding prompts)
   - tool-call formatting (valid JSON, correct tool and arguments) from agent-style prefixes
   - short reasoning items with exact answers
2. **Calibrate the anchors for free.** RouterBench already contains correctness results for 11 models, so you can fit each anchor's difficulty and discrimination (a two-parameter item-response model) without new API calls.
3. **Fit a new model's ability** with the anchor parameters held fixed (use `py-irt` or a small logistic-regression fit), per task type, with a confidence interval.
4. **Change the ranker's input from model names to model abilities**, so a new model is just a new ability vector.
5. **Make profiling resumable and rate-limit aware**: it should survive a 429 and continue the next day.

### Acceptance tests

- **Leave-one-model-out on RouterBench:** hide one of the 11 models, profile it from anchors only, and check that its predicted ranking matches its real accuracy (set a target in advance, e.g. Spearman correlation of at least 0.8).
- **Synthetic recovery:** simulated models with known ability are recovered within their confidence interval.
- **End to end:** adding a new local Ollama model with one command makes the router send suitable steps to it, with no retraining.

**Dependencies and hardware:** `py-irt` or SciPy; Ollama models for local profiling; free-tier APIs for hosted open models.

### Likely failure points

- **Rate limits:** OpenRouter's free models allow [50 requests a day until you've bought $10 of credits once, then 1,000](https://benchlm.ai/md/free-tier/openrouter.md). A 200-anchor profile can take days on the lower limit.
- **Contamination:** popular benchmark prompts may be in a model's training data, inflating its ability. Mix in a few anchors you write yourself.
- **One number isn't enough:** a model can be strong at code and weak at tool formatting — keep abilities per task type.

**Gate to Phase 6:** leave-one-model-out passes your target, and one new model has been onboarded end to end.

**Flags:** **\[PAID\]** only to profile frontier models — roughly 200 anchors × 1–2K tokens each, a few dollars per model (estimate). The one-time $10 OpenRouter top-up is worth it here. **Claims allowed:** **\[OFFLINE\]** — "new models routable from a 200-prompt profile, validated by leave-one-model-out".

## 13. Phase 6 — Hardening, security review, first public release (weeks 16–18, v0.5)

**Goal: a stranger can install it in ten minutes, it is safe by default, and every public claim matches its evidence label.**

### Build first

1. **Safe defaults:** listen on `127.0.0.1` only; an optional local access token; API keys read from the environment and never logged; `Authorization` headers redacted; no prompt text stored unless `--log-content` is set; request size limits and timeouts.
2. **Reliability:** retries with backoff, a fallback chain (never used for private requests), a health endpoint, and errors returned in the agent's own API format.
3. **Threat model** (`docs/security.md`): what the proxy sees, where data can go, what the privacy floor does and does not catch.
4. **Developer experience:** `router init` writes a starter config; `router doctor` checks Ollama, keys and ports; `router replay` estimates savings from the user's own logs, with the correct claim label.
5. **Packaging:** a PyPI package, a Docker image, and installation tested on Windows (or WSL) as well as Linux/macOS.
6. **Read-only decision page:** a small HTML page served by the proxy listing recent decisions and their reasons.
7. **Docs:** README with a short GIF of decision cards during a real session, integration guides, the claims policy (Section 15), CONTRIBUTING and issue templates.
8. **Optional:** a LiteLLM classifier plugin — check LiteLLM's "Customize your classifier" docs for the current plugin interface first.

### Acceptance tests

- A fresh virtual environment and a fresh Docker container each reach a working request in under ten minutes.
- A fake API key sent through the proxy never appears in any log or database file (automated grep test).
- The proxy refuses connections from other machines by default.
- `pip-audit` reports no known-vulnerable dependencies.
- End-to-end runs with two agents pass on the release build.
- Another person follows the README from scratch without your help.

### Likely failure points

- **Overclaiming in the README** — audit every number against its label.
- **Platform differences** — paths, line endings and Docker on Windows.
- **Skipping the review because nobody is available** — line up a reviewer by week 14.

**Gate to Phase 7:** the security review is complete and its findings fixed, the install test passes for an outside person, and `v0.5.0` is tagged and published.

**Flags:** **\[SECURITY\]** — someone else must review the proxy, privacy floor and logging before strangers use it (a senior student, a faculty member, a campus security club, or a public review request on the repository). **\[TESTERS\]** — one outside person for the install test. **Claims allowed:** everything earned in Phases 1–5 with its label.

## 14. Phase 7 — Real-user pilot and live benchmark (weeks 19–26, v0.6+)

**Goal: turn simulated and offline evidence into real evidence: a learning curve from real users, and task success and cost on a live coding benchmark.** This is the only phase you cannot complete alone.

### Part A — Real-user pilot \[TESTERS\]

1. **Recruit 5–10 testers** who already use Aider, Claude Code or OpenCode (classmates, open-source contributors). Start recruiting in Phase 5.
2. **Write a one-page protocol:** what is logged, that logs stay on their machine, how to opt out and delete data. If this is part of a college course or thesis, ask whether your institution needs ethics approval for studies with people.
3. **Opt-in export:** `router export --anonymize` writes decision and outcome rows (features, tiers, rewards, costs — no prompt text) that testers can choose to send you.
4. **Two weeks in shadow mode,** then learning switched on only for testers who agree, with the exploration cap from Phase 4.
5. **Measure per tester:** savings versus always-frontier, under-routing incidents they report, escalation rate, and the learning curve over their steps.

### Part B — Live benchmark \[PAID\] \[BIG MACHINE\]

1. **Run the TwinRouterBench dynamic track** (it drives an agent harness on SWE-bench Verified) on a **subset of 20–50 tasks**, not all 500.
2. **Compare on the same tasks:** always-frontier, your router, and a simple baseline.
3. **Machine:** SWE-bench recommends an [x86\_64 machine with at least 120 GB of free storage, 16 GB of RAM and 8 CPU cores](https://pypi.org/project/swebench/5.0.2/). Use a college lab machine or a VM paid with Azure student credit.
4. **Budget:** set a hard spending cap in config before starting; roughly US$50–150 for a subset, depending on the models (estimate).

### Acceptance tests

- At least 5 testers active for 2+ weeks, with exported logs.
- Every pilot claim states N testers, N steps and the label **\[REAL-USERS\]**.
- The live benchmark is re-runnable from a script, with spend recorded per task.

### Likely failure points

- **Tester drop-off** — keep setup to one command and check in weekly.
- **Too few outcomes to learn from** — report the curve honestly, even if flat.
- **Cost overruns** — the config spending cap must stop runs automatically.

### What justifies continuing after Phase 7

A positive real-user learning curve (savings rising without more under-routing) justifies a v1.0, a workshop paper and wider promotion. A flat curve still leaves you with a solid, privacy-aware, explainable step-level router and an honest evaluation, which is a strong portfolio result.

## 15. Claims policy

**Each public statement needs a specific kind of evidence; copy this table into `docs/claims.md` and check the README against it before every release.**

| Claim you may want to make | Minimum evidence | Earliest phase |
| --- | --- | --- |
| "Works with Aider / Claude Code / OpenCode" | Multi-step tasks completed through the proxy, versions listed | 1 |
| "Sensitive content stays local, fail-closed" | Labelled privacy test set + fail-closed test + security review | 2 (test), 6 (advertise) |
| "Step-aware routing saves X% on agent steps" | **\[OFFLINE\]** TwinRouterBench results with under-routing reported | 3 |
| "Step features beat prompt-only routing" | **\[OFFLINE\]** ablation table | 3 |
| "Adapts to new workloads" | **\[SIM\]** distribution-shift experiment | 4 |
| "Add a new model without retraining" | **\[OFFLINE\]** leave-one-model-out result | 5 |
| "Saved X% on my own usage" | **\[LIVE-SELF\]** your logs + replay report | 2 onwards |
| "Matches frontier success on SWE-bench at lower cost" | **\[LIVE-SELF\]** live benchmark subset, N tasks stated | 7 |
| "Gets cheaper the more you use it" | **\[REAL-USERS\]** learning curves from 5+ testers | 7 |

**Wording rules:** always state the dataset or population and its size; always report under-routing next to savings; say "estimated" when costs come from price tables rather than bills.

## 16. Where you need more than yourself and a laptop

**Only four things in the whole plan need money, a bigger machine or other people; plan for each before you reach it.**

| Flag | Where it appears | What exactly is needed | How to get it cheaply | Arrange by |
| --- | --- | --- | --- | --- |
| **\[PAID\]** | Phase 1 (only if testing Claude models), Phase 5 (frontier profiles), Phase 7 (live benchmark) | API credit: a few dollars per frontier profile; about US$50–150 for a 20–50 task live run (estimates) | One-time $10 OpenRouter top-up; Azure for Students credit; a hard spending cap in config | Week 13 |
| **\[BIG MACHINE\]** | Phase 7 live benchmark | x86\_64, 120 GB free disk, 16 GB RAM, 8 cores | College lab machine, or a VM on student credit | Week 16 |
| **\[TESTERS\]** | Phase 6 (1 install tester), Phase 7 (5–10 pilot users) | People who already use coding agents | Classmates, campus coding clubs, open-source communities around Aider and similar tools | Recruit from week 14 |
| **\[SECURITY\]** | Phase 6 (before public release) | Someone else reviews proxy exposure, key handling, logging and the privacy floor | A senior student, faculty member, campus security club, or a public review request on the repo | Ask by week 14 |

**Everything else — Phases 0 to 5 — can be done alone on a normal laptop for free.**

## Sources

Checked on 22 October 2026. Week counts, costs and performance targets in this plan are estimates.

- [Claude Code gateway protocol reference](https://code.claude.com/docs/en/llm-gateway-protocol.md) — `/v1/messages`, required headers, session-ID header
- [LiteLLM: Claude Code client setup](https://docs.litellm.ai/docs/proxy/client_setup/claude_code.md) — an example of a gateway serving `/v1/messages` to Claude Code
- [TwinRouterBench repository](https://github.com/CommonstackAI/TwinRouterBench) · [paper](https://arxiv.org/pdf/2605.18859) · [Hugging Face copy](https://huggingface.co/datasets/Amorph/TwinRouterBench)
- [RouterBench dataset card](https://huggingface.co/datasets/withmartian/routerbench/blob/main/README.md)
- [SWE-Router paper](https://arxiv.org/abs/2607.00053)
- [SWE-bench harness requirements](https://pypi.org/project/swebench/5.0.2/)
- [OpenRouter free-model limits](https://benchlm.ai/md/free-tier/openrouter.md)
- Earlier research docs in this series: the project evaluation, the router landscape, and the gaps and directions plan.
