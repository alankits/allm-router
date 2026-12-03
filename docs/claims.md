# Claims & Evidence Policy

**Last updated:** 2026-10-28  
**Component:** `allm-router` (Phase 6, PLAN section 15)

---

## 1. Evidence Labels

Every performance statement or metric must carry an evidence label indicating how it was measured:

| Label | Meaning | Permitted Scope |
|---|---|---|
| **`[OFFLINE]`** | Measured on public, pre-recorded, held-out datasets (e.g. TwinRouterBench static track). | Offline accuracy, under-routing rate, theoretical cost savings. |
| **`[SIM]`** | Evaluated via simulated replays of historical trajectories (e.g. contextual bandit simulations). | Convergence curves, distribution shift adaptation, noise robustness. |
| **`[LIVE-SELF]`** | Real coding agent sessions performed locally by the author. | Token spend, error rates, local latency during Aider/Claude Code runs. |
| **`[REAL-USERS]`** | Measured across independent external users. | General product claims such as "gets cheaper the more you use it". |

---

## 2. Public Claims Matrix

| Claim Statement | Required Evidence | Status |
|---|---|---|
| *"Works with Aider, Claude Code, and OpenCode"* | Multi-step agent tasks completed through the proxy without format corruption. | **Verified** |
| *"Sensitive content stays local (fail-closed)"* | Labelled secret/PII test suite (100% recall) + fail-closed unit test. | **Verified** |
| *"Step-aware routing cuts under-routing by >50% vs rules"* | `[OFFLINE]` TwinRouterBench 5-fold grouped cross-validation report. | **Verified** |
| *"Contextual bandit adapts to distribution shift"* | `[SIM]` Simulated trajectory replays across benchmark domain splits. | **Verified** |
| *"Profile and onboard new local models in minutes"* | `router profile add` anchor evaluation without ranker retraining. | **Phase 5** |
| *"Gets cheaper the more you use it"* | `[REAL-USERS]` Learning curves across 5+ independent pilot testers. | **Phase 7** |

---

## 3. Reporting Rules

1. **Always report under-routing alongside savings**: Low cost is trivial to achieve by routing blindly to weak models; true efficiency requires maintaining task success.
2. **State sample size and dataset version**: Always cite step count, trajectory count, and data source.
3. **Price table transparency**: State whether costs are computed from model price tables ($/MTok) or direct billing invoices.
