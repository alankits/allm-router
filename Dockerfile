# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv sync --frozen --no-dev


FROM python:3.12-slim AS runtime

RUN useradd --create-home --shell /bin/bash router && \
    mkdir -p /data && \
    chown -R router:router /data

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY config.example.yaml /app/config.yaml
COPY pyproject.toml README.md ./

ENV PATH="/app/.venv/bin:$PATH" \
    ROUTER_HOST="0.0.0.0" \
    ROUTER_PORT="8000" \
    ROUTER_DB_PATH="/data/router.db"

USER router

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1

CMD ["router", "serve", "--config", "/app/config.yaml"]
