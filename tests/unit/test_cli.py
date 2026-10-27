"""CLI tests (offline): `router log` prints logged decisions."""

from pathlib import Path

import yaml
from typer.testing import CliRunner

from router.cli import app
from router.core.types import Decision
from router.store.sqlite import DecisionStore

runner = CliRunner()


def _config_file(tmp_path: Path) -> Path:
    cfg = {
        "server": {"host": "127.0.0.1", "port": 8000},
        "log": {"db_path": str(tmp_path / "router.db"), "log_content": False},
        "tiers": {
            "local-small": {
                "provider": "ollama",
                "model": "qwen2.5-coder:3b",
                "base_url": "http://127.0.0.1:11434/v1",
            }
        },
        "routing": {"default_tier": "local-small"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_log_prints_decision_rows(tmp_path) -> None:
    cfg = _config_file(tmp_path)
    store = DecisionStore(tmp_path / "router.db")
    store.start_decision(
        Decision(model="qwen2.5-coder:3b", tier="local-small", source="fallback",
                 reason="no rule fired; using the default tier",
                 features={"has_tools": False, "context_tokens": 3}),
        session_id="sess-1",
        api_format="openai",
    )
    store.close()
    result = runner.invoke(app, ["log", "--config", str(cfg)])
    assert result.exit_code == 0
    assert "qwen2.5-coder:3b" in result.output
    assert "no rule fired; using the default tier" in result.output


def test_log_without_rows_is_friendly(tmp_path) -> None:
    cfg = _config_file(tmp_path)
    result = runner.invoke(app, ["log", "--config", str(cfg)])
    assert result.exit_code == 0
    assert "no decisions logged yet" in result.output


def test_doctor_reports_missing_key_env(monkeypatch, tmp_path) -> None:
    # a tier that requires an env var the environment does not provide
    cfg2 = tmp_path / "cfg2.yaml"
    cfg2.write_text(
        yaml.safe_dump(
            {
                "tiers": {
                    "hosted": {
                        "provider": "openai-compatible",
                        "model": "m",
                        "base_url": "https://x.example/v1",
                        "api_key_env": "HOSTED_API_KEY",
                    }
                },
                "routing": {"default_tier": "hosted"},
            }
        )
    )
    monkeypatch.delenv("HOSTED_API_KEY", raising=False)
    result = runner.invoke(app, ["doctor", "--config", str(cfg2)])
    assert result.exit_code == 1
    assert "HOSTED_API_KEY" in result.output
