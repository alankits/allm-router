"""Privacy tests: 100+ labelled dataset, 100% recall on secrets, FPR calculation,
path rules, PII detectors, and privacy policy integration (Phase 2 acceptance).
"""

import pytest

from router.config import (
    LogConfig,
    PrivacyConfig,
    RouterConfig,
    RoutingConfig,
    ServerConfig,
    TierConfig,
)
from router.core.normalize import from_openai
from router.core.types import Context
from router.privacy.detectors import detect_blocked_paths, detect_pii, detect_secrets
from router.privacy.floor import PrivacyFloor, PrivacyPolicy


def _synthetic_token(*parts: str) -> str:
    return "".join(parts)


# ---------------------------------------------------------------------------
# Labelled Dataset (>= 100 samples)
# Positives: Secrets, PII, Blocked Paths
# Negatives: Ordinary code, markdown, math, configs, URLs, hashes
# ---------------------------------------------------------------------------

SECRETS_POSITIVES = [
    ("OpenAI API key standard", "Here is my key: sk-abcdef1234567890abcdef1234567890"),
    ("OpenAI project API key", "Use sk-proj-1234567890abcdef1234567890abcdef1234"),
    ("Anthropic API key", "ANTHROPIC_KEY=sk-ant-api03-abcdef1234567890abcdef1234567890"),
    ("GitHub personal access token", "curl -H 'Authorization: token ghp_1234567890abcdef1234567890abcdef1234'"),
    ("GitHub OAuth token", "token: gho_1234567890abcdef1234567890abcdef1234"),
    ("AWS access key ID", "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE"),
    ("AWS secret access key", "aws_secret_access_key='wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY'"),
    (
        "Slack bot token",
        _synthetic_token(
            "SLACK_BOT_TOKEN=",
            "xo",
            "xb-",
            "123456789012-1234567890123-",
            "abcdefghijklmnopqrstuvwx",
        ),
    ),
    (
        "Stripe live secret key",
        _synthetic_token("sk_", "li", "ve_", "1234567890abcdef1234567890"),
    ),
    (
        "Stripe test secret key",
        _synthetic_token("sk_", "te", "st_", "1234567890abcdef1234567890"),
    ),
    ("RSA private key header", "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQE..."),
    ("EC private key header", "-----BEGIN EC PRIVATE KEY-----\nMHcCAQEE..."),
    ("OPENSSH private key header", "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNza..."),
    ("Generic private key", "-----BEGIN PRIVATE KEY-----\nMIIEvgIBADANBgkq..."),
    (".env secret assignment 1", "API_KEY=\"a8f9c0e1b2d3e4f5a6b7c8d9e0\""),
    (".env secret assignment 2", "CLIENT_SECRET='9876543210abcdef12345678'"),
    (".env password assignment", "password = \"SuperSecretP@ssw0rd!\""),
    (".env auth token", "AUTH_TOKEN=\"secret_token_1234567890\""),
    (".env private key var", "PRIVATE_KEY = 'my_top_secret_key_value'"),
    ("Bearer token", "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abcdef1234567890"),
]

PII_POSITIVES = [
    ("Email standard", "Contact developer at john.doe@example.org for support."),
    ("Email support", "Send inquiries to support-team@router.internal.io"),
    ("Email corporate", "Author: alice.smith@corp.megacorp.com"),
    ("Email simple", "admin@company.net"),
    ("Indian phone mobile 1", "Call me at +91 9876543210 immediately."),
    ("Indian phone mobile 2", "Contact number is +91-8765432109"),
    ("Indian phone mobile 3", "My mobile number is 9876543210."),
    ("Indian phone with zero prefix", "Reach us at 09123456789"),
    ("Indian phone space separated", "+91 7654321098"),
    ("US phone standard", "Office phone: (555) 123-4567"),
    ("US phone hyphenated", "Call +1-555-234-5678 for details."),
    ("US phone 10-digit", "Direct line: 555-345-6789"),
    ("Indian PAN card 1", "Tax ID / PAN: ABCDE1234F"),
    ("Indian PAN card 2", "Employee PAN is BNZPK9876Q"),
    ("Indian PAN card 3", "Pan number AAAPB1234C verified."),
    ("Indian Aadhaar card 1", "Aadhaar: 2345 6789 0123"),
    ("Indian Aadhaar card 2", "UID 9876 5432 1098"),
    ("Indian Aadhaar hyphenated", "Aadhaar: 3456-7890-1234"),
    ("US SSN 1", "Social Security Number: 123-45-6789"),
    ("US SSN 2", "SSN: 987-65-4321"),
    ("Credit card Visa", "Charge card: 4111 1111 1111 1111"),
    ("Credit card Mastercard", "Card number: 5555 5555 5555 5555"),
    ("Credit card chunked", "4000-1234-5678-9010"),
]

PATH_POSITIVES = [
    ("Blocked secrets path 1", "cat secrets/production.key"),
    ("Blocked secrets path 2", "read_file(path='secrets/db_creds.json')"),
    ("Blocked pem file", "export SSL_CERT='certs/server.pem'"),
    ("Blocked key file", "chmod 600 id_rsa.key"),
    ("Blocked env file 1", "source .env.production"),
    ("Blocked env file 2", "cp .env.local .env"),
    ("Blocked id_rsa", "ssh -i ~/.ssh/id_rsa user@host"),
]

NEGATIVES = [
    ("Python function definition", "def calculate_sum(a: int, b: int) -> int:\n    return a + b"),
    ("Python import block", "import os\nimport sys\nfrom pathlib import Path\nfrom typing import Any"),
    ("UUID string", "request_id = '123e4567-e89b-12d3-a456-426614174000'"),
    ("Git commit sha", "commit = 'd670460b4b4aece5915caf5c68d12f560a9fe3e4'"),
    ("Public GitHub URL", "Check documentation at https://github.com/CommonstackAI/TwinRouterBench"),
    ("Localhost IP", "Proxy listening on http://127.0.0.1:8000"),
    ("Zero IP", "bind_address = '0.0.0.0:8080'"),
    ("Port configuration", "server.port = 8000\nserver.host = '127.0.0.1'"),
    ("Standard timeout", "timeout_seconds = 30"),
    ("Max tokens config", "max_tokens = 4096"),
    ("Placeholder API key", "api_key = 'your_key_here'"),
    ("Placeholder password", "password = 'placeholder'"),
    ("Placeholder dummy", "SECRET_KEY = 'dummy'"),
    ("Placeholder xxx", "TOKEN = 'xxx'"),
    ("Placeholder null", "API_KEY = None"),
    ("Math arithmetic", "Calculate: 3 * 15 + 42 / 6 - 8 = 44"),
    ("SQL query clean", "SELECT id, name, created_at FROM users WHERE status = 'active' ORDER BY id DESC"),
    ("JSON payload", '{"status": "ok", "code": 200, "items": ["a", "b", "c"]}'),
    ("File path clean 1", "Open file `src/router/cli.py` for editing."),
    ("File path clean 2", "Run tests in `tests/unit/test_policy.py`."),
    ("Markdown text", "## 1. Getting Started\nInstall dependencies using `uv sync`."),
    ("Bash commands", "ls -la && git status && pytest -q"),
    ("Docker compose snippet", "version: '3.8'\nservices:\n  app:\n    build: ."),
    ("HTML tags", "<div class='container'><p>Hello World</p></div>"),
    ("CSS snippet", "body { margin: 0; padding: 10px; background-color: #f0f0f0; }"),
    ("Hex color codes", "colors: #ffffff, #000000, #3498db, #2ecc71"),
    ("Version strings", "v0.1.0, 3.12.2, 2.14.1, 1.32.4"),
    ("Error log trace", "ValueError: invalid literal for int() with base 10: 'abc'"),
    ("English explanation", "The router acts as an OpenAI-compatible proxy between agents and models."),
    ("System prompt", "You are an expert coding assistant specializing in Python and TypeScript."),
    ("FastAPI route def", "@app.get('/health')\ndef health():\n    return {'status': 'healthy'}"),
    ("Ruff config", "[tool.ruff]\nline-length = 100\ntarget-version = 'py312'"),
    ("Pytest fixture", "@pytest.fixture\ndef client():\n    return TestClient(app)"),
    ("Loop iteration", "for idx, item in enumerate(items):\n    print(f'{idx}: {item}')"),
    ("List comprehension", "[x * 2 for x in numbers if x % 2 == 0]"),
    ("Dictionary access", "value = data.get('key', 'default_val')"),
    ("Try except block", "try:\n    result = 10 / divisor\nexcept ZeroDivisionError:\n    result = 0"),
    ("Regex comment", "# Match any word character: \\w+"),
    ("Documentation note", "Note: sessions are sticky by default to protect prompt caching locality."),
    ("Table headers", "| Name | Tier | Price | Model |"),
    ("Table row", "| local-small | local | 0.00 | qwen2.5-coder:3b |"),
    ("Standard log output", "2026-10-27 19:43:25 INFO: Uvicorn running on http://127.0.0.1:8000"),
    ("HTTP headers clean", "Content-Type: application/json\nAccept: text/event-stream"),
    ("UUID v4 generator", "import uuid\nu = str(uuid.uuid4())"),
    ("Base64 clean string", "SGVsbG8gV29ybGQ="),  # 'Hello World'
    ("Query params", "https://api.example.com/v1/search?q=machine+learning&page=2"),
    ("Curl command clean", "curl -X POST http://127.0.0.1:8000/v1/chat/completions"),
    ("Memory address", "Object at 0x7f8b2c0e4a90"),
    ("Timestamp UTC", "2026-10-27T19:43:25.123Z"),
    ("Boolean values", "enabled = True\nstream = False\nstrict = True"),
    ("Numeric constants", "PI = 3.1415926535\nE = 2.7182818284"),
    ("Enum definition", "class Status(Enum):\n    PENDING = 'pending'\n    ACTIVE = 'active'"),
]


@pytest.fixture
def config() -> RouterConfig:
    return RouterConfig(
        server=ServerConfig(),
        log=LogConfig(),
        tiers={
            "local-small": TierConfig("local-small", "ollama", "qwen2.5-coder:3b", "http://127.0.0.1:11434/v1"),
            "hosted-large": TierConfig("hosted-large", "openai-compatible", "gpt-4o", "https://api.openai.com/v1"),
        },
        routing=RoutingConfig(default_tier="hosted-large"),
        aliases={"auto": None},
        privacy=PrivacyConfig(
            enabled=True,
            local_tier="local-small",
            blocked_paths=["secrets/**", "*.pem", "*.key", ".env*", "*id_rsa*"],
        ),
    )


def test_dataset_size() -> None:
    total_positives = len(SECRETS_POSITIVES) + len(PII_POSITIVES) + len(PATH_POSITIVES)
    total_negatives = len(NEGATIVES)
    total = total_positives + total_negatives
    assert total >= 100, f"Privacy dataset must have >= 100 samples, got {total}"
    assert total_positives >= 50
    assert total_negatives >= 50


def test_secrets_recall_is_100_percent() -> None:
    """PLAN acceptance: Secrets recall must be 100%."""
    missed = []
    for label, sample in SECRETS_POSITIVES:
        hits = detect_secrets(sample)
        if not hits:
            missed.append(label)

    recall = (len(SECRETS_POSITIVES) - len(missed)) / len(SECRETS_POSITIVES)
    assert recall == 1.0, f"Secrets recall was {recall * 100:.1f}%. Missed: {missed}"


def test_pii_recall() -> None:
    missed = []
    for label, sample in PII_POSITIVES:
        hits = detect_pii(sample)
        if not hits:
            missed.append(label)

    recall = (len(PII_POSITIVES) - len(missed)) / len(PII_POSITIVES)
    assert recall >= 0.95, f"PII recall was {recall * 100:.1f}%. Missed: {missed}"


def test_path_rules_recall() -> None:
    blocked = ["secrets/**", "*.pem", "*.key", ".env*", "*id_rsa*"]
    missed = []
    for label, sample in PATH_POSITIVES:
        hits = detect_blocked_paths(sample, blocked)
        if not hits:
            missed.append(label)

    assert not missed, f"Path rules missed: {missed}"


def test_false_positive_rate_on_negatives() -> None:
    """PLAN acceptance: record false positive rate and keep it low."""
    blocked = ["secrets/**", "*.pem", "*.key", ".env*", "*id_rsa*"]
    fp_cases = []
    for label, sample in NEGATIVES:
        sec_hits = detect_secrets(sample)
        pii_hits = detect_pii(sample)
        path_hits = detect_blocked_paths(sample, blocked)
        if sec_hits or pii_hits or path_hits:
            fp_cases.append((label, sec_hits, pii_hits, path_hits))

    fpr = len(fp_cases) / len(NEGATIVES)
    # Target FPR < 5%
    assert fpr < 0.05, f"FPR was {fpr * 100:.1f}% ({len(fp_cases)}/{len(NEGATIVES)}): {fp_cases}"


def test_privacy_floor_forces_local_tier(config: RouterConfig) -> None:
    """Ensure sensitive requests route to local tier with source='privacy'."""
    policy = PrivacyPolicy(config)
    floor = PrivacyFloor(config)

    req = from_openai(
        {
            "model": "auto",
            "messages": [
                {"role": "user", "content": "My secret API key is sk-1234567890abcdef1234567890"}
            ],
        }
    )
    res, _ = floor.check(req)
    assert res.hit
    feats = {"privacy_hit": res.hit, "privacy_reasons": res.reasons}

    decision = policy.decide(req, feats, Context(config=config))
    assert decision is not None
    assert decision.source == "privacy"
    assert decision.tier == "local-small"
    assert decision.model == "qwen2.5-coder:3b"
    assert "privacy floor" in decision.reason.lower()


def test_header_marks_session_private(config: RouterConfig) -> None:
    """A request header can mark the request / session private."""
    floor = PrivacyFloor(config)
    req = from_openai({"model": "auto", "messages": [{"role": "user", "content": "clean text"}]})
    res, _ = floor.check(req, headers={"x-router-private": "true"})
    assert res.hit
    assert any("header" in r.lower() for r in res.reasons)


def test_clean_request_passes_through_privacy_policy(config: RouterConfig) -> None:
    policy = PrivacyPolicy(config)
    req = from_openai({"model": "auto", "messages": [{"role": "user", "content": "Hello there"}]})
    feats = {"privacy_hit": False, "privacy_reasons": []}
    decision = policy.decide(req, feats, Context(config=config))
    assert decision is None  # passes through to next policy in chain


def test_incremental_scanning_skips_cached_messages(config: RouterConfig) -> None:
    floor = PrivacyFloor(config)
    req1 = from_openai({"model": "auto", "messages": [{"role": "user", "content": "Message 1"}]})
    _, hashes1 = floor.check(req1)
    assert len(hashes1) == 1

    # Second turn includes Message 1 plus new Message 2
    req2 = from_openai(
        {
            "model": "auto",
            "messages": [
                {"role": "user", "content": "Message 1"},
                {"role": "user", "content": "Message 2 with sk-abcdef1234567890abcdef1234567890"},
            ],
        }
    )
    res2, hashes2 = floor.check(req2, scanned_hashes=hashes1)
    assert res2.hit
    assert len(hashes2) == 2
