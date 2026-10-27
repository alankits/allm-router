# OpenCode through allm-router

OpenCode supports custom OpenAI-compatible providers; add the router as one.

## Setup (confirm exact keys against OpenCode's docs — this file follows the
## shape used by recent OpenCode versions)

```json
{
  "provider": {
    "name": "allm-router",
    "base-url": "http://127.0.0.1:8000/v1",
    "api-key": "dummy",
    "models": {
      "auto": { "name": "auto (router) " },
      "qwen3:8b": { "name": "Local qwen3:8b" }
    }
  }
}
```

Then select the `auto` model inside OpenCode and work normally; every request
is routed and logged like any other client.

## Notes

- Streaming and tool calls pass through unchanged.
- `uv run router log` is your audit trail for what OpenCode triggered.
- If OpenCode's provider config needs an explicit `/models` list, the router
  serves `GET /v1/models` with the `auto` alias included.
