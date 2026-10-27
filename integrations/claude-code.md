# Claude Code through allm-router

Claude Code connects through its Anthropic-base-URL override; the router serves
`/v1/messages` (text, tool_use/tool_result blocks, streaming) and forwards the
session-ID header.

## Setup

```bash
uv run router serve                                    # 127.0.0.1:8000

export ANTHROPIC_BASE_URL=http://127.0.0.1:8000
export ANTHROPIC_AUTH_TOKEN=dummy                      # any non-empty value
claude
```

Session stickiness: the router reads `x-claude-code-session-id` when Claude Code
sends it, else falls back to a content hash (no prompt text stored).

## Notes

- The `/v1/messages/count_tokens` endpoint answers with a coarse estimate
  (≈4 chars/token), never hitting the model.
- Model choice: `auto` routes per step; a concrete model name you set in Claude
  Code is honoured if it matches a configured tier or model.
- When the request is routed to a non-Anthropic backend (e.g. Ollama), the
  router translates in both directions; streaming stays frame-correct
  (`message_start`, content blocks, `message_stop`).
