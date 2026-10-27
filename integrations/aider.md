# Aider through allm-router

Aider runs every model call through the router's OpenAI-compatible endpoint.

## Setup

1. Start the router: `uv run router serve` (defaults to `127.0.0.1:8000`).
2. Point Aider at the proxy:

```bash
aider --openai-api-base http://127.0.0.1:8000/v1 --openai-api-key dummy \
      --model auto
```

`auto` is the router alias for "pick a tier per step"; you can also list any
configured model explicitly (check `curl http://127.0.0.1:8000/v1/models`).

## Notes

- Tool calls and streaming are forwarded untouched; the router only rewrites
  the `model` field.
- Each decision is visible in the `x-router-decision` response header
  (model, tier, source, reason) and in `uv run router log`.
- Small local models may be weaker at Aider's tool formats than the frontier
  models Aider expects; the rules send tool-heavy steps to the larger tier.
