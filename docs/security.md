# Security & Privacy Model

**Last updated:** 2026-10-28  
**Component:** `allm-router` (Phase 2 & Phase 6, PLAN sections 9 & 13)

---

## 1. Threat Model & Design Principles

The primary objective of `allm-router` is to enable cost-effective, multi-tier LLM routing for coding agents while ensuring that **no sensitive credentials, private source code, or personally identifiable information (PII) ever leak to external cloud providers.**

### Core Tenets:
1. **Safe by default**: Proxy binds strictly to `127.0.0.1` (localhost).
2. **Fail-Closed Privacy**: If an incoming request triggers any privacy detector, it is unconditionally locked to the `local_tier` (`qwen2.5-coder:1.5b` or local Ollama). If the local model is offline or errors, the router **returns an HTTP 503 error**; it **never** falls back to a hosted or cloud model.
3. **No Prompt Text Storage**: By default, SQLite logs record message hashes, extracted step features, latency, tokens, and decisions, but **no raw prompt text**.
4. **Credential Isolation**: Upstream provider API keys are read from environment variables, never written to disk or logged, and sanitized from any diagnostic output.

---

## 2. Privacy Floor Detectors

The privacy floor ([src/router/privacy/detectors.py](file:///home/alans/Projects/allm-router/src/router/privacy/detectors.py)) scans incoming canonical messages for:

- **Secret Keys & Tokens**:
  - OpenAI API keys (`sk-...`)
  - Anthropic API keys (`sk-ant-...`)
  - GitHub Personal Access Tokens (`ghp_...`, `github_pat_...`)
  - AWS access keys (`AKIA...`) and secret keys
  - Slack API tokens (`xoxb-...`, `xoxp-...`)
  - Stripe API keys (`sk_live_...`, `rk_live_...`)
  - RSA / OpenSSH / EC private key blocks (`-----BEGIN ... PRIVATE KEY-----`)
  - Common `.env` password / token assignment patterns
  - HTTP `Authorization: Bearer <token>` credentials
- **Personally Identifiable Information (PII)**:
  - Email addresses
  - Indian PAN Cards (Permanent Account Numbers)
  - Indian Aadhaar Card numbers (12-digit spaced patterns)
  - Indian mobile numbers (+91 formats)
  - US Social Security Numbers (SSNs)
  - Major Credit Card numbers (Luhn-compliant format checks)
- **Blocked Path Rules**:
  - Configurable file path globs matching sensitive project files (e.g., `secrets/**`, `*.pem`, `*.key`, `.env*`, `*id_rsa*`).
- **Explicit Client Headers**:
  - `x-router-private`, `x-private`, or `x-private-session` header flags force privacy mode for an entire conversation.

---

## 3. Incremental Scanning Performance

To maintain low routing overhead (<10 ms latency) on long conversation contexts (32K+ tokens), message contents are hashed with SHA-256 and cached per session. Only new message blocks are scanned on subsequent turns.
