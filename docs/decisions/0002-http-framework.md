# 0002 — HTTP framework: FastAPI, used thinly

Status: accepted (2026-10-23)

## Context

The proxy needs async request handling, server-sent-event streaming, easy injection of
fake adapters in tests, and must forward request bodies without dropping or changing
fields agents depend on (`tool_choice`, `stream_options`, `response_format`, ...).
Constraints: solo student, ₹0, must be explainable.

## Options

| Option | How it works | Pros | Cons | Cost | Licence | Maturity / maintenance |
|---|---|---|---|---|---|---|
| FastAPI 0.161.0 | Routing + Pydantic validation + dependency injection on Starlette | `dependency_overrides` makes fakes trivial; most docs and tutorials | Validation could strip unknown fields; core deps now include `opentelemetry-api` | Free | MIT | Very active |
| Starlette 1.9.0 | Minimal ASGI toolkit (FastAPI's base) | Small; streaming responses | Validation and dependency injection by hand | Free | BSD-3-Clause | Active |
| Litestar 2.25.0 | Typed framework with DI | Fast, typed | Smaller ecosystem; 71 listed deps; fewer learning resources | Free | MIT | Active |
| aiohttp 3.14.5 | Server and client in one | Mature | Different style; weaker test/validation story | Free | Apache-2.0 AND MIT | Mature |
| No framework (raw ASGI) | Hand-written ASGI callable | Maximum learning | Routing, errors and SSE reinvented; more bugs | Free | — | — |

## Criteria and weights

Fits free + solo (30%), simplicity / learning value (20%), correctness / robustness (20%),
ecosystem & maintenance (15%), lock-in / reversibility (15%).

## Evidence (checked 2026-10-23)

PyPI JSON API for fastapi, starlette, litestar, aiohttp, uvicorn (0.54.0): versions,
licences, `requires_dist`. FastAPI core deps: starlette, pydantic, typing-extensions,
typing-inspection, annotated-doc, opentelemetry-api.

## Recommendation

FastAPI, used thinly: request bodies are taken as a raw dict (or a permissive model with
`extra="allow"`) so nothing is dropped. Server: uvicorn. FastAPI beats Starlette on
testability (`dependency_overrides`), Litestar and aiohttp on ecosystem and learning
material, and raw ASGI on correctness.

## Trade-offs we accept

More dependencies than Starlette alone; some framework "magic" to explain.

## Reversal trigger

If most routes bypass FastAPI features (raw `Request` everywhere), drop to Starlette;
the code is nearly identical.
