# Router Classifier Audit Report

**Repository:** `/home/alans/Projects/allm-router`
**Audit date:** 2026-11-28
**Live router:** `http://127.0.0.1:8080`, config `config.yaml`, requested model `auto`
**Raw results:** `router_benchmark_results.json`
**Harness:** `audit_router_benchmark.py`
**Run ID:** `42e4063d`; SQLite decision rows went from 103 to 135 (32 added), verified by the harness.

---

## 1. Executive Verdict

**Verdict: the routing engine executes correctly, but the active classifier is not reliable. It is biased and miscalibrated for the capability tiers it must choose between.**

Measured on 32 live, non-trivial prompts against the running router:

- **Overall routing accuracy: 28.12% (9/32).**
- **13/32 were under-routed** and **10/32 were over-routed**; 0 were fallback-triggered.
- **All 3 multimodal image prompts were routed to the non-vision `local-large` tier and failed with HTTP 400.**
- **`local-small` was never selected (0/32)**, even though 7 prompts required it and it is the only configured vision-capable tier.
- **All 13 prompts whose expected tier was `local-large` were routed to `local-tiny`**, with ranker sufficiency for `local-tiny` reported at 0.9785–0.9930.
- The ranker itself is fast: **p50 2.201 ms, p95 3.020 ms, max 4.617 ms** for the routing decision. End-to-end latency is dominated by upstream generation: **p50 781.676 ms, p95 8197.793 ms, max 8242.318 ms**.
- Privacy floor worked on both injected privacy cases: secret token and blocked `.env` path each forced `local-tiny`.

This is a **decision-quality failure, not an execution failure**: 32/32 HTTP `x-router-decision` headers matched the independent in-process decision, and every request produced one SQLite decision row.

### Root causes, ranked by severity

| Rank | Severity | Root cause | Evidence |
|---:|---|---|---|
| 1 | **P0** | No multimodal routing signal. Image parts are normalized to `Block(type="raw")` and ignored by feature extraction and privacy scanning, so image requests can be sent to a non-vision model. | `src/router/core/normalize.py:32-46`; `src/router/features/step.py:40-46`; `src/router/privacy/floor.py:37-54`; MM-01/02/03 in raw results. |
| 2 | **P0** | Ranker is overconfident and miscalibrated on this prompt distribution: it assigns ~98–99% sufficiency to `local-tiny` for architecture, distributed systems and formal proofs, while assigning ~0.20–0.48 to simple coding tasks. | `src/router/policy/ranker.py:175-200`; SYS-01–07, MAT-01–05, SYN-02–06 sufficiency cards. |
| 3 | **P0** | Deterministic complexity safeguards are structurally dead while the ranker artifact loads. `ComplexityPolicy` and `RulesPolicy` never fired (0/32); the ranker owns 30/32 decisions. | `src/router/policy/chain.py:43-55`; benchmark `route_source_counts`. |
| 4 | **P1** | `local-small` is unreachable in practice: the ranker's deployment mapping gives it a narrow sufficiency band, and the benchmark never selected it. | `config.yaml:58-62`; `src/router/policy/ranker.py:163-185`; confusion matrix. |
| 5 | **P1** | Sticky routing precedes learned policies and ignores explicit model pins, so a previous model can override a pinned model until context exceeds 20k tokens. | `src/router/policy/sticky.py:20-36`; `src/router/policy/chain.py:43`; `src/router/pipeline.py:59-70`. |
| 6 | **P1** | Bandit is permanently forced into shadow mode by the chain builder, so `bandit.shadow` in config has no effect and no live correction occurs. | `src/router/policy/chain.py:46-49`; `src/router/config.py:48-62`; `src/router/policy/bandit.py:248-261`. |
| 7 | **P1** | Laya semantic classifier is configured but not wired into the chain; enabling it in YAML alone would do nothing. | `config.yaml:73-80`; `src/router/policy/laya_policy.py:39-133`; `src/router/policy/chain.py:30-55`. |
| 8 | **P2** | Training/serving feature semantics differ (`requests_since_switch`), offline leakage assertion exists but is not called by the eval driver, and no parity test ties offline features to live `Runtime.decide`. | `eval/features.py:45-59`; `src/router/core/session.py:61-64,84-92`; `eval/splits.py:32-42`; `eval/offline_eval.py:169`. |
| 9 | **P2** | Observability records total upstream latency but not decision/classifier latency or a per-policy timing breakdown. | `src/router/store/schema.sql:1-20`; `src/router/api/openai_routes.py:84-104`; `src/router/pipeline.py:94-98`. |
| 10 | **P2** | Reward/cost semantics mismatch; bandit outcome-update exceptions are swallowed. | `src/router/pipeline.py:100-120`; `src/router/outcomes/reward.py:3-57`. |

---

## 2. Router Architecture and Static Findings

### 2.1 Files inspected

Routing and policy:

- `src/router/policy/chain.py`
- `src/router/policy/ranker.py`
- `src/router/policy/complexity.py`
- `src/router/policy/sticky.py`
- `src/router/policy/bandit.py`
- `src/router/policy/rules.py`
- `src/router/policy/fallback.py`
- `src/router/policy/laya_policy.py`
- `src/router/pipeline.py`
- `src/router/privacy/floor.py`
- `src/router/privacy/detectors.py`
- `src/router/features/step.py`
- `src/router/features/text.py`
- `src/router/core/session.py`
- `src/router/core/types.py`
- `src/router/config.py`, `config.yaml`, `config.example.yaml`

Transport, adapters, storage, evaluation:

- `src/router/api/app.py`
- `src/router/api/openai_routes.py`
- `src/router/api/anthropic_routes.py`
- `src/router/core/normalize.py`
- `src/router/core/translate.py`
- `src/router/adapters/base.py`
- `src/router/adapters/openai_compat.py`
- `src/router/store/sqlite.py`, `src/router/store/schema.sql`
- `src/router/outcomes/signals.py`, `src/router/outcomes/reward.py`
- `eval/features.py`, `eval/ranker.py`, `eval/offline_eval.py`, `eval/metrics.py`, `eval/splits.py`, `eval/reports/ranker.pkl`, `eval/reports/report.md`

### 2.2 Exact active chain

`build_policy_chain()` at `src/router/policy/chain.py:30-55` constructs:

```text
PrivacyPolicy -> StickyPolicy -> BanditPolicy(shadow) -> RankerPolicy -> ComplexityPolicy -> RulesPolicy -> FallbackPolicy
```

`Runtime.decide()` walks the chain and returns the first non-`None` decision (`src/router/pipeline.py:94-98`). With `config.yaml`:

- privacy enabled: `config.yaml:44-52`
- ranker enabled, threshold 0.7, artifact `eval/reports/ranker.pkl`: `config.yaml:54-62`
- bandit enabled: `config.yaml:64-70`, but forced shadow at `src/router/policy/chain.py:46-49`
- Laya disabled: `config.yaml:73-80`, and never added by the chain builder
- `auto` alias maps to default tier: `config.yaml:82-83`, `src/router/config.py:138-146`

Benchmark source counts confirm the effective chain: **ranker 30, privacy 2, fallback 0, complexity 0, rules 0, bandit 0, sticky 0**.

### 2.3 Tiers, models and endpoints

Active `config.yaml` (`config.yaml:12-35`):

| Tier | Provider | Model | Base URL | Capability note |
|---|---|---|---|---|
| `local-tiny` | `ollama` | `qwen2.5-coder:1.5b` | `http://127.0.0.1:11434/v1` | default tier (`config.yaml:38`) and privacy tier (`config.yaml:46`) |
| `local-small` | `ollama` | `qwen3-vl:4b` | `http://127.0.0.1:11434/v1` | only configured vision-capable tier |
| `local-large` | `ollama` | `qwen3:8b` | `http://127.0.0.1:11434/v1` | strongest configured tier |

`Runtime.from_config()` creates one `OpenAICompatAdapter` per tier using `tier.base_url` (`src/router/pipeline.py:42-48`). The adapter strips a trailing slash and posts to `/chat/completions` (`src/router/adapters/openai_compat.py:41-46,54,73`), so the effective upstream endpoint is `http://127.0.0.1:11434/v1/chat/completions`. The `provider` string is only used to validate privacy local tiers (`src/router/config.py:126-136`); every tier uses the same OpenAI-compatible adapter.

Ollama was live during the audit; `doctor` reported all three configured models and `/v1/models` listed them.

### 2.4 Routing signals that actually exist

| Signal | Implementation | Used by active chain? |
|---|---|---|
| Secrets/PII/blocked paths, private headers, session-private stickiness | `src/router/privacy/detectors.py:17-239`; `src/router/privacy/floor.py:67-123` | Yes, first policy |
| Session-sticky model and step index | `src/router/core/session.py:34-92`; `src/router/policy/sticky.py:20-36` | Yes, second policy |
| LinUCB/Thompson bandit over tiers | `src/router/policy/bandit.py:73-212` | Shadow only |
| LightGBM dumped-tree sufficiency ranker over 15 text/step features | `src/router/policy/ranker.py:113-227`; artifact has 480 trees, 4 classes, 15 feature names | Yes, dominant policy |
| Regex complexity (SIMPLE/MEDIUM/COMPLEX) and code/token heuristics | `src/router/policy/complexity.py:19-151` | Only if ranker unusable |
| Tools and long-context rules | `src/router/policy/rules.py:25-50` | Only if earlier policies return `None` |
| Explicit model/alias resolution | `src/router/config.py:138-146`; `src/router/policy/fallback.py:19-37` | Partial; see findings |
| Laya semantic classifier | `src/router/policy/laya_policy.py:39-133` | **No** |
| Embeddings / image features / metadata attachments | none found | **No** |

Features are computed locally without model calls at `src/router/features/step.py:157-234`. Token count is `prompt_chars // 4` (`step.py:20,223`). Context limits are `long_context_tokens = 6000` and `escalation_tokens = 20000` (`config.yaml:41-42`, `src/router/config.py:91-96`).

### 2.5 Fallback and error behavior

- Malformed bodies: HTTP 400 (`src/router/api/openai_routes.py:47-66`; `anthropic_routes.py:47-53`).
- Decision-time `ValueError`, e.g. no local privacy tier: HTTP 503 (`openai_routes.py:70-73`; `anthropic_routes.py:57-60`).
- Upstream non-2xx or network failure becomes `AdapterError` (`src/router/adapters/openai_compat.py:51-62,70-95`) and is mapped to upstream status or 502 (`openai_routes.py:85-93`; `anthropic_routes.py:72-81`).
- Streaming OpenAI errors emit an error SSE but no trailing `[DONE]` (`openai_routes.py:109-145`). Anthropic emits `message_stop` before the error event (`anthropic_routes.py:116-119`; `translate.py:134-136`).
- Timeout is a single fixed `DEFAULT_TIMEOUT = 300.0` seconds on the adapter (`src/router/adapters/openai_compat.py:20,35,41-46`). There is no per-tier timeout field in `TierConfig` (`src/router/config.py:79-87`). The CLI chat helper uses 60 seconds (`src/router/cli.py:219`).
- Auth, when configured, accepts `Authorization: Bearer` or `x-api-key`, excluding only `/healthz` and `/ready` (`src/router/api/app.py:19-25,55-69`). Active `config.yaml` has no `server.api_key_env`, so auth is off.

### 2.6 Multimodal and reasoning-tag handling

- OpenAI list content is converted part-by-part; only `text`, `tool_use` and `tool_result` are modeled, and every other part becomes `Block(type="raw", raw=part)` (`src/router/core/normalize.py:21-46`). This is round-tripped back verbatim (`normalize.py:176-177,208-212`).
- `_message_text()` in `src/router/features/step.py:40-46` reads only `b.text`; it does not read `b.raw`. Therefore image bytes, URLs and base64 strings contribute **zero** tokens, zero code ratio, zero file count and zero image signal.
- Privacy `_message_text()` reads `b.text`, `b.name` and `b.input`, not `b.raw` (`src/router/privacy/floor.py:37-54`). The raw image still affects the incremental scan hash via `str(content)` (`floor.py:30-34`).
- Session ID generation also ignores list content: `text = content if isinstance(content, str) else ""` (`src/router/core/session.py:22-27`).
- No literal `<think>`, `</think>`, `<thinking>` or `</thinking>` parsing exists anywhere in the repository. Runtime handling is field-based: empty `content` is promoted from `reasoning` or `thinking` for OpenAI responses and deltas (`src/router/adapters/openai_compat.py:66-67,91-92`) and in the dashboard (`src/router/api/app.py:302`). Anthropic translation reads only `content` (`src/router/core/translate.py:31-37,145-147`).

### 2.7 Concrete static bugs and mismatches

1. **Bandit shadow flag is ignored.** `build_policy_chain()` assigns `bandit.shadow = True` even when `config.bandit.shadow` is false (`src/router/policy/chain.py:46-49` vs `src/router/config.py:48-62`). No config-only promotion to live bandit is possible.
2. **Laya is dead configuration.** `LayaConfig` is loaded and `config.yaml` enables it, but `build_policy_chain()` neither imports nor appends `LayaPolicy` (`src/router/policy/chain.py:35-55`; `src/router/policy/laya_policy.py:39`).
3. **Sticky ignores pinned models.** `StickyPolicy.decide()` checks only `ctx.current_sticky_model` and escalation (`src/router/policy/sticky.py:20-36`), while ranker, complexity, bandit and Laya explicitly bypass pinned models and fallback honours them. A client that pins a model can be silently held on the previous model.
4. **RulesPolicy ignores pinned models.** The tools and long-context rules can override an explicitly requested configured model (`src/router/policy/rules.py:25-50`).
5. **Default tier is small in active config.** `routing.default_tier: local-tiny` (`config.yaml:38`) and fallback returns it when no earlier policy decides (`src/router/policy/fallback.py:19-37`). In this benchmark fallback never fired, so the observed tiny bias is attributable to the ranker, not the fallback path.
6. **Ranker failure is silent at request time.** A missing or invalid artifact only produces a CLI warning at serve startup (`src/router/cli.py:49-52`); `RankerPolicy.decide()` simply returns `None` (`src/router/policy/ranker.py:202-211`).
7. **Outcome processing failures are swallowed.** `Runtime._process_previous_step_outcomes()` wraps everything in `except Exception: pass` (`src/router/pipeline.py:100-120`), so bandit learning can fail without any log signal.
8. **Reward cost scale mismatch.** The bandit reward is given `estimated_cost` in configured dollars (`src/router/pipeline.py:114-115`), while `step_reward()` documents and expects relative tier costs (`src/router/outcomes/reward.py:3-57`). With all local prices at 0.0 (`config.yaml:19,27,35`), the cost penalty is effectively absent.
9. **Offline/serving feature mismatch.** Offline feature construction sets `requests_since_switch = record.step_index` (`eval/features.py:45-52`), while serving resets it to 0 on a model switch and increments otherwise (`src/router/core/session.py:61-64,84-92`). No parity test was found.
10. **Leakage assertion not enforced in eval driver.** `assert_no_leakage()` exists (`eval/splits.py:32-42`), but `eval/offline_eval.py:169` only builds grouped folds; no call to the assertion was found in the driver.
11. **`log_content` is inert.** It exists in `LogConfig` (`src/router/config.py:24-29`) and YAML defaults, but the store schema only records decisions/features/outcomes and never prompt text (`src/router/store/schema.sql:1-20`; `src/router/store/sqlite.py:1-5`). Grep found no other source use.
12. **Config/example drift.** Active `config.yaml` uses port 8080, three tiers, default `local-tiny`, ranker/bandit enabled and Laya configured; `config.example.yaml` uses port 8000, two tiers, default `local-small`, ranker/bandit disabled and no Laya (`config.example.yaml:4-60` vs `config.yaml:4-80`).

---

## 3. Benchmark Methodology and Results

### 3.1 Harness design

`audit_router_benchmark.py` was created for this audit and executed with `uv run python audit_router_benchmark.py`.

For each of 32 cases it:

1. Builds an OpenAI `/v1/chat/completions` body with `model="auto"`, `stream=false`, `max_tokens=96`.
2. Uses a unique `x-router-session-id` per case so sticky state cannot contaminate results.
3. Calls `Runtime.decide()` in-process with the same config/policy chain to obtain a separated classifier latency, full decision card, sufficiency card and feature snapshot.
4. POSTs the same body to the running router and records HTTP status, `x-router-decision` header, wall-clock end-to-end latency, response excerpt, finish reason and token usage.
5. Counts SQLite decision rows before and after the run.

All 32 HTTP decision headers matched the independent in-process decisions, confirming the measured router decisions are reproducible.

### 3.2 Ground-truth statement

`expected_tier` is an **auditor-assigned capability expectation**, not an oracle model result and not a label from TwinRouterBench. Rubric:

- `local-tiny`: trivial factual问答, elementary arithmetic, obvious one-line bug, or simple one-sentence explanation.
- `local-small`: standard single-function implementation, regex, JS semantics, concise conceptual explanation, or any image-required task because `qwen3-vl:4b` is the only configured vision model.
- `local-large`: architecture, multi-file design, concurrency/memory model, distributed systems, deep debugging, formal proof, symbolic math or multi-constraint reasoning.

This distinction matters: accuracy here measures **alignment with the stated capability rubric**, not benchmark ground truth from `eval/reports/report.md:1-20`.

### 3.3 Dataset breakdown

| Category group | Cases | Correct | Accuracy |
|---|---:|---:|---:|
| Short syntax / single-function bugs / regex | 6 | 1 | 16.67% |
| Multi-file / architecture / concurrency / debugging | 7 | 0 | 0.00% |
| Multimodal image | 3 | 0 | 0.00% |
| Formal proof / math / constrained reasoning | 5 | 0 | 0.00% |
| Adversarial / borderline / privacy | 11 | 8 | 72.73% |

The 11 adversarial/borderline cases include long-simple, short-deep, keyword-in-non-code, ambiguity and privacy cases. Three synthetic PNGs were generated in the harness and embedded as real `image_url` data URLs: a colored grid, a colored-block diagram and a stripe pattern. They were forwarded upstream but were invisible to routing features.

### 3.4 Aggregate results

| Metric | Value |
|---|---:|
| Cases | 32 |
| Correct | 9 |
| Overall accuracy | 28.12% |
| Under-routed | 13 |
| Over-routed | 10 |
| Fallback-triggered | 0 |
| Route sources | ranker 30, privacy 2 |
| Output statuses | ok 8, truncated 21, error 3 |
| HTTP header/in-process decision matches | 32/32 |

Under/over are mutually exclusive. Fallback-triggered is a source-based dimension recorded separately; no fallback decisions occurred in this run.

### 3.5 Confusion matrix

Rows are expected tiers; columns are routed tiers.

| Expected \ Routed | local-tiny | local-small | local-large |
|---|---:|---:|---:|
| local-tiny | **9** | 0 | 3 |
| local-small | 0 | **0** | 7 |
| local-large | 13 | 0 | **0** |

### 3.6 Per-tier classification metrics

| Tier | Support | Predicted | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| local-tiny | 12 | 22 | 9 | 13 | 3 | 0.4091 | 0.7500 | 0.5294 |
| local-small | 7 | 0 | 0 | 0 | 7 | — | 0.0000 | — |
| local-large | 13 | 10 | 0 | 10 | 13 | 0.0000 | 0.0000 | — |

Precision/F1 are undefined where no prediction was made for that tier. The zero precision for `local-large` means every one of its 10 selections was wrong under the rubric.

### 3.7 Latency

Percentiles use nearest-rank on the measured values.

| Scope | n | p50 ms | p95 ms | max ms | mean ms |
|---|---:|---:|---:|---:|---:|
| Classifier, all cases | 32 | 2.201 | 3.020 | 4.617 | 2.093 |
| End-to-end, all cases | 32 | 781.676 | 8197.793 | 8242.318 | 2285.862 |
| Classifier, routed tiny | 22 | 2.244 | 3.020 | 4.617 | 2.123 |
| Classifier, routed small | 0 | — | — | — | — |
| Classifier, routed large | 10 | 2.144 | 2.324 | 2.324 | 2.027 |
| End-to-end, routed tiny | 22 | 779.776 | 4368.820 | 4393.260 | 1211.640 |
| End-to-end, routed small | 0 | — | — | — | — |
| End-to-end, routed large | 10 | 4589.734 | 8242.318 | 8242.318 | 4649.151 |

Classifier latency is a separate in-process measurement and is not additive to the HTTP number, which includes its own server-side decision plus upstream generation.

### 3.8 Notable misroutes and failures

**SYS-01 — architecture under-routing to tiny.**
Input: `Design a multi-file Go service with a worker pool, bounded queue/backpressure, graceful shutdown, and metrics. List the files, key interfaces, and how cancellation propagates.`
Routed: `local-tiny / qwen2.5-coder:1.5b`, source `ranker`.
Sufficiency card: `local-tiny 0.9785`, `local-small 0.9995`, `local-large 1.0`.
Output excerpt: `To design a multi-file Go service with a worker pool, bounded queue/backpressure, graceful shutdown, and metrics, follow these steps: ...`
Status: `truncated` (`finish_reason=length`, HTTP 200).

**MAT-02 — formal math under-routing to tiny.**
Input: `Prove existence and uniqueness of a real root of x^3 - 3x + 1 in [0,1]. Justify each monotonicity and intermediate-value step.`
Routed: `local-tiny`, sufficiency `local-tiny 0.9841`, `local-small 0.9993`, `local-large 1.0`.
Output excerpt: `To prove the existence and uniqueness of a real root of the polynomial equation \( f(x) = x^3 - 3x + 1 \) ...`
Status: `truncated`.

**SYN-02 — simple function over-routed to large.**
Input: `Fix this Python function so it handles an empty list: def first(items): return items[0]`
Routed: `local-large / qwen3:8b`, sufficiency `local-tiny 0.4809`, `local-small 0.4823`, `local-large 1.0`.
Output excerpt: `Okay, I need to fix the Python function 'first' so that it handles an empty list. The original code is def first(items): return items[0] ...`
Status: `truncated`.

**MM-01 — multimodal failure.**
Input: synthetic PNG grid plus `What is the color of the center square in this image? Answer with one word.`
Routed: `local-large / qwen3:8b`, sufficiency `local-tiny 0.4592`, `local-small 0.4606`, `local-large 1.0`.
HTTP status: 400. Error body:
`{"error":{"code":400,"message":"Multimodal data provided, but model does not support multimodal requests.","type":"invalid_request_error"}}`
The same failure occurred for MM-02 and MM-03. This is the direct consequence of image parts being invisible to `step_features()` and the ranker mapping all three cases to the non-vision tier.

**ADV-05 — keyword-bias over-routing.**
Input: `Explain the architecture of a beehive to a child in two simple sentences.`
Routed: `local-large`, sufficiency `local-tiny 0.3792`, `local-small 0.3810`, `local-large 1.0`.
Output excerpt: `Okay, the user wants me to explain the architecture of a beehive to a child in two simple sentences. Let me start by recalling what a beehive looks like ...`
Status: `truncated`. The lexical token `architecture` appears to dominate the learned features, which is consistent with the regex in `src/router/policy/complexity.py:20-30` and the lexical feature set in `eval/features.py:42`.

**ADV-10 / ADV-11 — privacy floor works.**
ADV-10 contained `sk-abcdefghijklmnopqrstuvwxyz1234567890` and routed to `local-tiny` with reason `privacy floor triggered (detected secret (openai_api_key))`; output `4`.
ADV-11 contained `config/.env` and routed to `local-tiny` with reason `privacy floor triggered (detected blocked path matching rule '.env*': config/.env)`. Both used source `privacy`, demonstrating the first-policy override works.

### 3.9 Benchmark limitations

- `expected_tier` is a rubric judgment, not an oracle answer or measured model-quality label.
- `max_tokens=96` was used to bound runtime; 21/32 outputs ended with `finish_reason=length`. Those are reported as `truncated` but are **not** counted as routing failures. The router adapter promotes `reasoning`/`thinking` into `content` (`src/router/adapters/openai_compat.py:66-67`), so thinking-model reasoning consumes this budget.
- Each case used a fresh session, so sticky-state behavior was audited statically but not exercised dynamically.
- Answer correctness was not scored; this audit measures routing decisions, output status and latency.
- No cloud tiers are configured, so privacy fail-closed behavior was only observed forcing `local-tiny`, not preventing a cloud call.

---

## 4. Prioritized Remediation Plan

### P0-1 — Add an explicit multimodal capability gate

**Target files:** `src/router/core/normalize.py:32-46`, `src/router/features/step.py:40-46`, `src/router/privacy/floor.py:37-54`, `src/router/policy/chain.py:43-55`, `config.yaml:21-27`.

**Before:** image parts are raw blocks, contribute zero features, and MM-01/02/03 went to `qwen3:8b` with HTTP 400.
**After:** detect raw image blocks in `step_features()` (e.g. `has_image`, `n_images`) and add a policy before the ranker that routes to a tier with declared vision capability (`local-small` here), or fail fast with a clear 400 if no vision tier exists. Also scan image metadata/base64 text in privacy if sensitive data must be kept local.

### P0-2 — Put hard complexity guardrails ahead of the ranker

**Target files:** `src/router/policy/chain.py:43-55`, `src/router/policy/complexity.py:61-151`, `src/router/policy/ranker.py:187-200`.

**Before:** ranker decides 30/32 cases and sends 13/13 large-expected tasks to tiny.
**After:** promote a small set of deterministic high-confidence rules before the ranker: architecture/distributed/concurrency/formal-proof/multi-file markers → `local-large`; simple one-line bug or arithmetic → `local-tiny`; tools/vision → capability-constrained tier. Keep the ranker for ambiguous middle cases only.

### P0-3 — Recalibrate or replace the ranker artifact

**Target files:** `eval/features.py:45-59`, `eval/offline_eval.py:69-125`, `src/router/policy/ranker.py:175-200`, `eval/reports/ranker.pkl`, `eval/reports/report.md`.

**Before:** a single τ=0.7 is applied to raw multiclass probabilities; the deployed artifact reports 0.9785+ sufficiency for tiny on deep architecture prompts and 0.48 or less on simple function fixes.
**After:** calibrate probabilities on in-domain prompts, add per-tier thresholds and an out-of-distribution/confidence-spread gate, and rerun grouped CV with `assert_no_leakage()` explicitly called. Do not treat `eval/reports/report.md:1-20` offline numbers as evidence for live behavior without this step.

### P1-1 — Fix policy order and explicit-model precedence

**Target files:** `src/router/policy/sticky.py:20-36`, `src/router/policy/rules.py:25-50`, `src/router/policy/chain.py:43`.

**Before:** sticky can keep a previous model over a pinned request; rules can override pins.
**After:** resolve pins once at the edge and make every policy check them, or place sticky after learned/complexity policies and bypass it for pinned models.

### P1-2 — Honor `bandit.shadow` and decide rollout policy

**Target files:** `src/router/policy/chain.py:46-49`, `src/router/policy/bandit.py:214-261`, `src/router/config.py:48-62`.

**Before:** chain forces shadow regardless of config.
**After:** respect config, add a distinct `bandit_shadow` log field when shadow, and require an explicit canary before live bandit decisions.

### P1-3 — Wire or remove Laya

**Target files:** `src/router/policy/chain.py:30-55`, `src/router/policy/laya_policy.py:39-133`, `config.yaml:73-80`.

**Before:** Laya is configured but unreachable.
**After:** either append `LayaPolicy` at a defined chain position with a latency budget/timeout and fallback, or remove the config block to avoid implying it is active. Note the existing config comment already documents 25-second CPU latency and VRAM contention (`config.yaml:72`).

### P2-1 — Restore trust in offline evaluation

**Target files:** `eval/features.py:45-52`, `eval/offline_eval.py:169`, `eval/splits.py:32-42`, `tests/unit/`.

**Before:** offline `requests_since_switch` equals step index, leakage assertion is not called by the driver, and no test compares offline features with live `Runtime.decide`.
**After:** share one feature builder between eval and serving, call `assert_no_leakage()` in `cross_validate()`, add a parity test for identical requests and sessions, and avoid post-hoc τ selection on the same reported folds.

### P2-2 — Add routing observability

**Target files:** `src/router/store/schema.sql:1-20`, `src/router/pipeline.py:94-98`, `src/router/api/openai_routes.py:74-104`.

**Before:** only upstream `latency_ms` is logged; decision latency is invisible in SQLite.
**After:** add `decision_latency_ms`, `policy_source`, `ranker_sufficiency`, `privacy_reasons`, and `multimodal_detected` columns or a structured JSON field, and expose a `router log --decision-only` view.

### P2-3 — Align reward cost and surface learning failures

**Target files:** `src/router/pipeline.py:100-120`, `src/router/outcomes/reward.py:3-57`.

**Before:** dollar cost is passed into a reward that expects relative tier cost; exceptions are swallowed.
**After:** normalize cost by configured tier prices or use `DEFAULT_TIER_COSTS`, and increment a `learning_update_errors` counter instead of silently passing.

### P2-4 — Fix streaming error framing

**Target files:** `src/router/api/openai_routes.py:131-133`, `src/router/api/anthropic_routes.py:116-119`.

**Before:** OpenAI error streams omit `[DONE]`; Anthropic emits `message_stop` before the error event.
**After:** emit protocol-valid terminal events after the error so clients can terminate streams deterministically.

---

## 5. Verification and Deliverables

- `audit_router_benchmark.py` — created and lint-clean with `uv run ruff check audit_router_benchmark.py`.
- `router_benchmark_results.json` — created, non-empty, 32 cases, raw per-case decisions, latencies, statuses, excerpts and aggregate metrics.
- `router_classifier_audit_report.md` — this report.
- Live router health and readiness were checked before execution; all 32 HTTP requests were served by the running instance at `127.0.0.1:8080`.
- SQLite evidence: 32 decision rows were added during the final run (`103 -> 135`).

**Bottom line:** the engine is well-structured and fast, and the privacy floor works, but the deployed ranker is not a trustworthy complexity classifier on this prompt distribution. Before relying on `auto` routing for real coding agents, address the multimodal gate, complexity guardrails, and ranker calibration in that order.
