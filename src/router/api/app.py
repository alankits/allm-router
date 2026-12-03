"""FastAPI app factory (ADR 0002: FastAPI used thinly, raw dict bodies kept)."""

from __future__ import annotations

import hmac
import html
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from router.api import anthropic_routes, openai_routes
from router.pipeline import Runtime
from router.store.sqlite import DecisionStore


def _configured_api_key(runtime: Runtime) -> str | None:
    env_name = runtime.config.server.api_key_env
    if env_name:
        val = os.environ.get(env_name)
        if val:
            return val
    return os.environ.get("ROUTER_API_KEY") or None


def create_app(config_path: str = "config.yaml", runtime: Runtime | None = None) -> FastAPI:
    """Build the proxy app.

    In production: `create_app("config.yaml")` loads the YAML config, the SQLite
    store and the rule chain. In tests: pass a pre-built `Runtime` with fake
    adapters (ADR 0002: dependency injection keeps tests offline).
    """
    if runtime is None:
        from router.config import load_config
        from router.policy.chain import build_policy_chain

        config = load_config(config_path)
        store = DecisionStore(config.log.db_path)
        runtime = Runtime.from_config(config, store, build_policy_chain(config))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            # Runtime.aclose closes adapters that own HTTP clients and then the store;
            # it skips anything without an aclose (like the FakeAdapter in tests).
            await runtime.aclose()

    app = FastAPI(title="allm-router", version="0.1.0", lifespan=lifespan)
    app.state.runtime = runtime

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        if request.url.path in {"/healthz", "/ready"}:
            return await call_next(request)
        expected = _configured_api_key(runtime)
        if expected:
            auth_hdr = request.headers.get("authorization", "")
            token = ""
            if auth_hdr.lower().startswith("bearer "):
                token = auth_hdr[7:].strip()
            elif request.headers.get("x-api-key"):
                token = request.headers.get("x-api-key", "").strip()
            if not token or not hmac.compare_digest(token, expected):
                return JSONResponse({"error": {"message": "unauthorized", "type": "authentication_error"}}, status_code=401)
        return await call_next(request)

    app.include_router(openai_routes.router)
    app.include_router(anthropic_routes.router)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        try:
            runtime.store.count()
            tiers_ok = len(runtime.config.tiers) > 0
            if not tiers_ok:
                return JSONResponse({"status": "not_ready", "reason": "no tiers configured"}, status_code=503)
            return JSONResponse({"status": "ready", "tiers": len(runtime.config.tiers)}, status_code=200)
        except Exception as exc:
            return JSONResponse({"status": "not_ready", "reason": str(exc)}, status_code=503)

    @app.get("/", response_class=HTMLResponse)
    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard() -> str:
        """Interactive decision dashboard & test playground (Phase 6, PLAN section 13)."""
        rows = list(runtime.store.last(50))
        html_rows = []
        for r in rows:
            priv_badge = "<span style='color:#ef4444;font-weight:bold'>YES</span>" if r["privacy_hit"] else "<span style='color:#10b981'>no</span>"
            cost_str = f"${r['estimated_cost']:.6f}" if r["estimated_cost"] is not None else "-"
            lat_str = f"{r['latency_ms']:.0f} ms" if r["latency_ms"] is not None else "-"
            err_val = html.escape(str(r["error"])) if r["error"] else ""
            err_span = f"<br><span style='color:#ef4444'>{err_val}</span>" if err_val else ""
            ts = html.escape(str(r["timestamp"] or "")[:19])
            chosen_model = html.escape(str(r["chosen_model"] or ""))
            tier = html.escape(str(r["tier"] or ""))
            source = html.escape(str(r["source"] or ""))
            reason = html.escape(str(r["reason"] or ""))
            step_str = html.escape(str(r["step_index"])) if r["step_index"] is not None else "-"
            html_rows.append(
                f"<tr><td>{r['id']}</td><td>{step_str}</td>"
                f"<td>{ts}</td><td><b>{chosen_model}</b></td><td>{tier}</td>"
                f"<td>{source}</td><td>{priv_badge}</td><td>{cost_str}</td><td>{lat_str}</td>"
                f"<td>{reason}{err_span}</td></tr>"
            )
        tbody = "\n".join(html_rows) or "<tr><td colspan='10'>No decisions logged yet</td></tr>"
        return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>allm-router Live Playground & Dashboard</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; margin: 2rem; background: #0f172a; color: #f8fafc; line-height: 1.5; }}
.container {{ max-width: 1200px; margin: 0 auto; }}
h1 {{ color: #f8fafc; margin-bottom: 0.2rem; font-size: 26px; }}
p.sub {{ color: #94a3b8; margin-top: 0; margin-bottom: 1.5rem; }}
.card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 1.25rem; margin-bottom: 2rem; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.2); }}
.card h2 {{ margin-top: 0; font-size: 18px; color: #38bdf8; display: flex; align-items: center; gap: 8px; }}
textarea {{ width: 100%; box-sizing: border-box; background: #0f172a; border: 1px solid #475569; border-radius: 6px; padding: 10px; color: #f8fafc; font-family: inherit; font-size: 14px; resize: vertical; min-height: 80px; }}
.controls {{ display: flex; gap: 12px; margin-top: 10px; align-items: center; flex-wrap: wrap; }}
select, button {{ background: #334155; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 8px 14px; font-size: 14px; cursor: pointer; }}
button.primary {{ background: #2563eb; border-color: #3b82f6; font-weight: 600; }}
button.primary:hover {{ background: #1d4ed8; }}
.decision-result {{ display: none; margin-top: 15px; padding: 12px; background: #0f172a; border-left: 4px solid #38bdf8; border-radius: 4px; }}
.decision-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin-bottom: 10px; }}
.stat-box {{ background: #1e293b; padding: 8px 12px; border-radius: 4px; border: 1px solid #334155; }}
.stat-label {{ font-size: 11px; text-transform: uppercase; color: #94a3b8; font-weight: bold; }}
.stat-val {{ font-size: 15px; font-weight: bold; color: #f8fafc; }}
.response-box {{ margin-top: 10px; background: #111827; border: 1px solid #374151; border-radius: 6px; padding: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; white-space: pre-wrap; max-height: 350px; overflow-y: auto; color: #e5e7eb; }}
table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; font-size: 13px; }}
th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #334155; }}
th {{ background: #273549; font-weight: 600; color: #94a3b8; }}
tr:hover {{ background: #28374d; }}
</style>
</head>
<body>
<div class="container">
<h1>allm-router Live Playground & Dashboard</h1>
<p class="sub">Step-aware proxy routing across local Ollama tiers.</p>

<div class="card">
<h2>Prompt Playground (Test Model Routing)</h2>
<div style="margin-bottom:8px;display:flex;gap:8px;flex-wrap:wrap">
  <span style="font-size:12px;color:#94a3b8;align-self:center">Quick test prompts:</span>
  <button style="padding:4px 8px;font-size:12px;background:#1e293b;border:1px solid #475569" onclick="setPrompt('What is 15 * 12?')">⚡ Simple (Tiny)</button>
  <button style="padding:4px 8px;font-size:12px;background:#1e293b;border:1px solid #475569" onclick="setPrompt('Write a python function to check if a string is a palindrome')">🛠️ Medium (Small)</button>
  <button style="padding:4px 8px;font-size:12px;background:#1e293b;border:1px solid #475569" onclick="setPrompt('Write a concurrent worker pool in Go with channels and mutex synchronization')">🧠 Complex (Large)</button>
  <button style="padding:4px 8px;font-size:12px;background:#1e293b;border:1px solid #ef4444;color:#fca5a5" onclick="setPrompt('My OpenAI key is sk-1234567890abcdef1234567890')">🔒 Privacy Floor</button>
</div>
<textarea id="promptInput" onkeydown="if((event.ctrlKey || event.metaKey) && event.key === 'Enter') sendPrompt()" placeholder="Type any prompt here to see which model takes it... (Ctrl+Enter to send)"></textarea>
<div class="controls">
<label style="color:#94a3b8;font-size:13px">Model:
<select id="modelSelect">
  <option value="auto">auto (Smart Router)</option>
  <option value="qwen2.5-coder:1.5b">qwen2.5-coder:1.5b (Tier 0)</option>
  <option value="qwen3-vl:4b">qwen3-vl:4b (Tier 1)</option>
  <option value="qwen3:8b">qwen3:8b (Tier 2)</option>
</select>
</label>
<label style="color:#94a3b8;font-size:13px">Max Tokens:
<select id="maxTokensSelect">
  <option value="512" selected>512 (Fast response)</option>
  <option value="1024">1024 (Standard)</option>
  <option value="2048">2048 (Long)</option>
  <option value="0">Unlimited</option>
</select>
</label>
<button class="primary" id="sendBtn" onclick="sendPrompt()">Send Prompt</button>
<span style="color:#64748b;font-size:12px">Press Ctrl+Enter to send</span>
<span id="loadingSpan" style="display:none;color:#38bdf8;font-size:13px">Routing & streaming...</span>
</div>

<div id="decisionCard" class="decision-result">
<div class="decision-grid">
  <div class="stat-box">
    <div class="stat-label">Model Selected</div>
    <div class="stat-val" id="resModel" style="color:#38bdf8">-</div>
  </div>
  <div class="stat-box">
    <div class="stat-label">Tier</div>
    <div class="stat-val" id="resTier">-</div>
  </div>
  <div class="stat-box">
    <div class="stat-label">Decision Source</div>
    <div class="stat-val" id="resSource">-</div>
  </div>
  <div class="stat-box">
    <div class="stat-label">Latency</div>
    <div class="stat-val" id="resLatency">-</div>
  </div>
</div>
<div style="font-size:13px;color:#94a3b8;margin-bottom:6px"><b>Reason:</b> <span id="resReason" style="color:#e2e8f0">-</span></div>
<div class="response-box" id="resContent"></div>
</div>
</div>

<div class="card">
<h2>Recent Decisions Log</h2>
<table>
<thead>
<tr>
<th>ID</th><th>Step</th><th>Time (UTC)</th><th>Model</th><th>Tier</th><th>Source</th><th>Privacy</th><th>Cost</th><th>Latency</th><th>Reason</th>
</tr>
</thead>
<tbody id="decisionsTable">
{tbody}
</tbody>
</table>
</div>
</div>

<script>
function setPrompt(text) {{
  document.getElementById("promptInput").value = text;
  document.getElementById("promptInput").focus();
}}

async function sendPrompt() {{
  const prompt = document.getElementById("promptInput").value.trim();
  if (!prompt) return;
  const model = document.getElementById("modelSelect").value;
  const maxTokEl = document.getElementById("maxTokensSelect");
  const maxTokVal = maxTokEl ? parseInt(maxTokEl.value, 10) : 512;
  const sendBtn = document.getElementById("sendBtn");
  const loading = document.getElementById("loadingSpan");
  const card = document.getElementById("decisionCard");
  const contentBox = document.getElementById("resContent");

  sendBtn.disabled = true;
  loading.style.display = "inline";
  contentBox.innerText = "Routing prompt and waiting for first token...";
  card.style.display = "block";

  const t0 = performance.now();
  const timer = setInterval(() => {{
    document.getElementById("resLatency").innerText = Math.round(performance.now() - t0) + " ms";
  }}, 100);

  try {{
    const reqBody = {{
      model: model,
      stream: true,
      messages: [{{ role: "user", content: prompt }}]
    }};
    if (maxTokVal > 0) {{
      reqBody.max_tokens = maxTokVal;
    }}

    const res = await fetch("/v1/chat/completions", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify(reqBody)
    }});

    // Extract router decision immediately from response headers!
    const decisionHdr = res.headers.get("x-router-decision");
    let dec = {{}};
    if (decisionHdr) {{
      try {{ dec = JSON.parse(decisionHdr); }} catch(e) {{}}
    }}
    document.getElementById("resModel").innerText = dec.model || "Unknown";
    document.getElementById("resTier").innerText = dec.tier || "-";
    document.getElementById("resSource").innerText = dec.source || "-";
    document.getElementById("resReason").innerText = dec.reason || "-";

    if (!res.ok) {{
      const errText = await res.text();
      contentBox.innerText = "Error " + res.status + ": " + errText;
      return;
    }}

    // Read SSE stream in real time
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let accumulated = "";
    contentBox.innerText = "";

    while (true) {{
      const {{ done, value }} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {{ stream: true }});
      const lines = buffer.split("\\n");
      buffer = lines.pop(); // keep last incomplete line

      for (const line of lines) {{
        const trimmed = line.trim();
        if (!trimmed || !trimmed.startsWith("data:")) continue;
        const dataPart = trimmed.slice(5).trim();
        if (dataPart === "[DONE]") break;
        try {{
          const parsed = JSON.parse(dataPart);
          if (parsed.choices && parsed.choices[0] && parsed.choices[0].delta) {{
            const delta = parsed.choices[0].delta;
            const textChunk = delta.content || delta.reasoning || delta.thinking || "";
            if (textChunk) {{
              accumulated += textChunk;
              contentBox.innerText = accumulated;
              contentBox.scrollTop = contentBox.scrollHeight;
            }}
          }}
        }} catch(e) {{}}
      }}
    }}

    if (!accumulated.trim()) {{
      contentBox.innerText = "[Empty response returned by upstream]";
    }}

    // Refresh page table after generation completes
    setTimeout(() => {{
      fetch("/dashboard").then(r => r.text()).then(html => {{
        const parser = new DOMParser();
        const doc = parser.parseFromString(html, "text/html");
        const newTbody = doc.getElementById("decisionsTable");
        if (newTbody) {{
          document.getElementById("decisionsTable").innerHTML = newTbody.innerHTML;
        }}
      }});
    }}, 600);
  }} catch (err) {{
    contentBox.innerText = "Network / execution error: " + err;
  }} finally {{
    clearInterval(timer);
    document.getElementById("resLatency").innerText = Math.round(performance.now() - t0) + " ms";
    sendBtn.disabled = false;
    loading.style.display = "none";
  }}
}}
</script>
</body>
</html>"""

    return app
