"""The `router` CLI: serve, log (v0.1). replay/eval/profile arrive in Phases 3-6."""

from __future__ import annotations

import os
from pathlib import Path

import typer

app = typer.Typer(help="allm-router: step-aware LLM router proxy for coding agents.")


def _load_dotenv(path: str = ".env") -> None:
    """Tiny .env loader: KEY=VALUE lines, never overriding the real environment."""
    env_file = Path(path)
    if not env_file.is_file():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


@app.command()
def serve(
    config: str = typer.Option("config.yaml", help="YAML config path."),
    host: str | None = typer.Option(None, help="Override the config's server.host."),
    port: int | None = typer.Option(None, help="Override the config's server.port."),
) -> None:
    """Start the proxy: listen for chat requests, route, log decisions."""
    import uvicorn

    _load_dotenv()
    from router.api.app import create_app
    from router.config import load_config
    from router.pipeline import Runtime
    from router.policy.fallback import FallbackPolicy
    from router.policy.rules import RulesPolicy
    from router.policy.sticky import StickyPolicy
    from router.store.sqlite import DecisionStore

    cfg = load_config(config)
    store = DecisionStore(cfg.log.db_path)
    runtime = Runtime(cfg, store, [StickyPolicy(cfg), RulesPolicy(cfg), FallbackPolicy(cfg)])
    bind_host = host or cfg.server.host
    bind_port = port or cfg.server.port
    typer.echo(f"allm-router serving on http://{bind_host}:{bind_port} (config: {config})")
    uvicorn.run(create_app(runtime=runtime), host=bind_host, port=bind_port, log_level="info")


@app.command("log")
def log_(
    config: str = typer.Option("config.yaml", help="YAML config path (for the db location)."),
    n: int = typer.Option(20, help="Rows to print."),
    session: str | None = typer.Option(None, "--session", help="Only this session's decisions."),
) -> None:
    """Print recent decisions from the SQLite log."""
    from router.config import load_config
    from router.store.sqlite import DecisionStore

    cfg = load_config(config)
    store = DecisionStore(cfg.log.db_path)
    rows = list(store.last(n, session_id=session))
    if not rows:
        typer.echo("no decisions logged yet")
        raise typer.Exit()
    typer.echo(
        f"{'id':>4}  {'timestamp':<23} {'model':<24} {'tier':<12} {'source':<8} "
        f"{'tok(in/out)':>12} {'cost':>10} {'ms':>8}  reason"
    )
    for r in rows:
        tokens = f"{r['prompt_tokens'] or '-'}/{r['completion_tokens'] or '-'}"
        cost = f"{r['estimated_cost'] or 0:.6f}"
        latency = f"{r['latency_ms'] or 0:.0f}" if r["latency_ms"] is not None else "-"
        reason = r["reason"] if not r["error"] else f"{r['reason']} [ERROR: {r['error']}]"
        timestamp = (r["timestamp"] or "")[:23].replace("T", " ")
        typer.echo(
            f"{r['id']:>4}  {timestamp:<23} {r['chosen_model']:<24} {r['tier']:<12} {r['source']:<8} "
            f"{tokens:>12} {cost:>10} {latency:>8}  {reason}"
        )
    store.close()


@app.command("doctor")
def doctor(config: str = typer.Option("config.yaml", help="YAML config path.")) -> None:
    """Check the config, the SQLite log and all configured backends."""
    _load_dotenv()
    from router.config import load_config

    problems: list[str] = []
    cfg = load_config(config)
    typer.echo(f"config: {config} ✓")
    for name, tier in cfg.tiers.items():
        key_env = tier.api_key_env
        if key_env and not os.environ.get(key_env):
            problems.append(f"tier {name}: env var {key_env} is not set")
        typer.echo(f"tier {name}: {tier.model} @ {tier.base_url} {'(key: $' + key_env + ')' if key_env else ''}")
    if Path(cfg.log.db_path).exists():
        typer.echo(f"decision log: {cfg.log.db_path} exists")
    else:
        typer.echo(f"decision log: {cfg.log.db_path} will be created on first serve")
    for problem in problems:
        typer.echo(f"problem: {problem}")
    raise typer.Exit(1 if problems else 0)


if __name__ == "__main__":
    app()
