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
    from router.policy.bandit import BanditPolicy
    from router.policy.chain import build_policy_chain
    from router.policy.ranker import RankerPolicy
    from router.store.sqlite import DecisionStore

    cfg = load_config(config)
    store = DecisionStore(cfg.log.db_path)
    policies = build_policy_chain(cfg)
    if any(isinstance(p, BanditPolicy) for p in policies):
        typer.echo(f"bandit enabled (algorithm={cfg.bandit.algorithm}, shadow=True)")
    if cfg.ranker.enabled and not any(isinstance(p, RankerPolicy) for p in policies):
        ranker_check = RankerPolicy(cfg)
        typer.echo(f"ranker disabled for this run: {ranker_check.load_error}")
    runtime = Runtime.from_config(cfg, store, policies)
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
        f"{'id':>4}  {'step':>4}  {'timestamp':<23} {'model':<24} {'tier':<12} {'source':<8} "
        f"{'priv':<4} {'tok(in/out)':>12} {'cost':>10} {'ms':>8}  reason"
    )
    for r in rows:
        tokens = f"{r['prompt_tokens'] or '-'}/{r['completion_tokens'] or '-'}"
        cost = f"{r['estimated_cost'] or 0:.6f}"
        latency = f"{r['latency_ms'] or 0:.0f}" if r["latency_ms"] is not None else "-"
        reason = r["reason"] if not r["error"] else f"{r['reason']} [ERROR: {r['error']}]"
        timestamp = (r["timestamp"] or "")[:23].replace("T", " ")
        step = f"{r['step_index']}" if r["step_index"] is not None else "-"
        priv = "yes" if r["privacy_hit"] else "no"
        typer.echo(
            f"{r['id']:>4}  {step:>4}  {timestamp:<23} {r['chosen_model']:<24} {r['tier']:<12} {r['source']:<8} "
            f"{priv:<4} {tokens:>12} {cost:>10} {latency:>8}  {reason}"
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


@app.command("feedback")
def feedback(
    session: str = typer.Argument(..., help="Session ID to score."),
    rating: str = typer.Argument(..., help="'good' or 'bad'."),
    config: str = typer.Option("config.yaml", help="YAML config path."),
) -> None:
    """Record explicit feedback (good/bad) for a session (PLAN section 11)."""
    _load_dotenv()
    from router.config import load_config
    from router.store.sqlite import DecisionStore

    rating_lower = rating.strip().lower()
    if rating_lower not in {"good", "bad"}:
        typer.echo("Error: rating must be 'good' or 'bad'")
        raise typer.Exit(1)
    is_good = rating_lower == "good"
    cfg = load_config(config)
    store = DecisionStore(cfg.log.db_path)
    outcome_id = store.record_feedback(session, is_good)
    if outcome_id is None:
        typer.echo(f"No decisions found for session {session!r}")
        raise typer.Exit(1)
    typer.echo(f"Recorded feedback {rating!r} for session {session} (outcome #{outcome_id})")
    store.close()


@app.command("replay")
def replay(
    config: str = typer.Option("config.yaml", help="YAML config path."),
    session: str | None = typer.Option(None, "--session", help="Filter by session ID."),
) -> None:
    """[LIVE-SELF] Replay decisions from SQLite log and estimate cost and tier distribution."""
    _load_dotenv()
    from router.config import load_config
    from router.store.sqlite import DecisionStore

    cfg = load_config(config)
    store = DecisionStore(cfg.log.db_path)
    decisions = list(store.last(1000, session_id=session))
    if not decisions:
        typer.echo("No decisions to replay.")
        raise typer.Exit()

    total_cost = 0.0
    tier_counts: dict[str, int] = {}
    under_count = 0
    privacy_count = 0

    for d in decisions:
        tier = d["tier"]
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        cost = float(d["estimated_cost"] or 0.0)
        total_cost += cost
        if d["privacy_hit"]:
            privacy_count += 1
        if d["error"]:
            under_count += 1

    typer.echo(f"--- Replay Report [LIVE-SELF] ({len(decisions)} steps) ---")
    for t, count in sorted(tier_counts.items()):
        typer.echo(f"  Tier {t}: {count} ({count/len(decisions):.1%})")
    typer.echo(f"Total estimated spend: ${total_cost:.4f}")
    typer.echo(f"Privacy-enforced steps: {privacy_count}")
    typer.echo(f"Error steps: {under_count}")
    store.close()


@app.command("init")
def init(
    output: str = typer.Option("config.yaml", help="Output config path."),
) -> None:
    """Initialize a starter config.yaml (Phase 6)."""
    out_path = Path(output)
    if out_path.exists():
        typer.echo(f"{output} already exists; not overwriting.")
        raise typer.Exit(1)
    example = Path("config.example.yaml")
    if example.exists():
        out_path.write_text(example.read_text())
    else:
        typer.echo("config.example.yaml not found.")
        raise typer.Exit(1)
    typer.echo(f"Created {output} from config.example.yaml.")


@app.command("chat")
def chat(
    url: str = typer.Option("http://127.0.0.1:8080/v1/chat/completions", help="Router endpoint URL."),
    model: str = typer.Option("auto", help="Model to request ('auto' enables smart routing)."),
) -> None:
    """Interactive chat prompt: type prompts and see live router decisions directly in terminal."""
    import json

    import httpx

    typer.secho("==================================================", fg=typer.colors.CYAN)
    typer.secho(f"  allm-router Interactive Terminal (Model: {model})", fg=typer.colors.CYAN, bold=True)
    typer.secho("  Type 'exit' or 'quit' to stop.", fg=typer.colors.WHITE)
    typer.secho("==================================================\n", fg=typer.colors.CYAN)

    client = httpx.Client(timeout=60.0)
    messages: list[dict[str, str]] = []

    while True:
        try:
            prompt = typer.prompt("You")
        except (KeyboardInterrupt, EOFError):
            typer.echo("\nGoodbye!")
            break
        if prompt.strip().lower() in {"exit", "quit"}:
            typer.echo("Goodbye!")
            break
        if not prompt.strip():
            continue

        messages.append({"role": "user", "content": prompt})
        try:
            resp = client.post(url, json={"model": model, "messages": messages})
            decision_header = resp.headers.get("x-router-decision", "{}")
            dec = json.loads(decision_header) if decision_header else {}
            chosen_model = dec.get("model", "unknown")
            chosen_tier = dec.get("tier", "-")
            source = dec.get("source", "-")
            reason = dec.get("reason", "")

            typer.secho(
                f"\n[ROUTER DECISION] Model: {chosen_model} | Tier: {chosen_tier} | Source: {source}",
                fg=typer.colors.MAGENTA,
                bold=True,
            )
            typer.secho(f"[REASON] {reason}\n", fg=typer.colors.BRIGHT_BLACK)

            data = resp.json()
            reply = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            typer.secho(f"{chosen_model}:\n{reply}\n", fg=typer.colors.GREEN)
            messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            typer.secho(f"\n[Error] {e}\n", fg=typer.colors.RED)


if __name__ == "__main__":
    app()
