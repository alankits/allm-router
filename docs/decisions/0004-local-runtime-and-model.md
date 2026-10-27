# 0004 — Local runtime: Ollama; models qwen2.5-coder:3b and qwen3:8b

Status: accepted (2026-10-23)

## Context

Dev machine: RTX 3050 Laptop (6 GB VRAM), 16 GB RAM, i5-13450HX. We need an
OpenAI-compatible local endpoint with streaming and tools. Phase 0 uses two local tiers
and no hosted tier (hosted moves to Phase 2, after the privacy floor).

## Options

| Option | How it works | Pros | Cons | Cost | Licence | Maturity / maintenance |
|---|---|---|---|---|---|---|
| Ollama 0.40.8 (0.40.0 installed) | Daemon + model library + OpenAI-compatible `/v1` | Installed; documented streaming, tools, `include_usage`; agents document it | `tool_choice` unsupported; context size only via Modelfile `num_ctx` | Free | MIT (unverified) | Very active |
| llama.cpp server (latest tag v0.7.0) | GGUF server with OpenAI-compatible endpoint | Full control, lean | Manage GGUFs and flags by hand | Free | MIT (unverified) | Very active |
| LM Studio | GUI app with local server | Friendly | Closed source (unverified); hard to script in CI | Free | Proprietary (unverified) | Active |
| vLLM 0.32.0 | High-throughput serving engine | Throughput | Built for large GPUs; poor fit for 6 GB (unverified) | Free | Apache-2.0 (unverified) | Very active |
| Don't add a local runtime | Hosted only | Nothing to install | Costs money; privacy floor impossible | Paid | — | — |

## Criteria and weights

Fits free + solo (30%), simplicity / learning value (20%), correctness / robustness (20%),
ecosystem & maintenance (15%), lock-in / reversibility (15%).

## Evidence (checked 2026-10-23)

- Ollama OpenAI compatibility docs: https://docs.ollama.com/api/openai-compatibility
- Model tags: https://ollama.com/library/qwen2.5-coder/tags — `qwen2.5-coder:3b` 1.9 GB,
  32K context; `7b` 4.7 GB.
- GitHub releases API: ollama v0.40.8 (2026-10-21), llama.cpp v0.7.0 (2026-10-15);
  PyPI: vllm 0.32.0. `nvidia-smi`: 6144 MiB VRAM.

## Decision

Ollama. Tiers for Phase 0:
- **local-small:** `qwen2.5-coder:3b` — fits fully in VRAM with room for context.
- **local-large:** `qwen3:8b` (already installed, 5.2 GB) — a thinking model; record a
  real stream as a fixture before step 0.10 to see how thinking output appears.

## Trade-offs we accept

No `tool_choice`; bigger context needs a Modelfile; both models do not fit in VRAM
together, so switching tiers costs load time (unverified — measure it).

## Reversal trigger

Ollama's OpenAI endpoint fails a contract test that llama.cpp passes, or we need a
setting Ollama does not expose.
