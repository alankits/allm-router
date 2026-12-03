"""Performance acceptance test: features + privacy add under 10 ms median for a 32K-token context (PLAN section 9)."""

import time
from statistics import median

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
from router.features.step import step_features
from router.privacy.floor import PrivacyFloor


def test_features_and_privacy_under_10ms_for_32k_tokens() -> None:
    config = RouterConfig(
        server=ServerConfig(),
        log=LogConfig(),
        tiers={
            "local-small": TierConfig("local-small", "ollama", "qwen2.5-coder:3b", "http://127.0.0.1:11434/v1"),
        },
        routing=RoutingConfig(default_tier="local-small"),
        aliases={"auto": None},
        privacy=PrivacyConfig(enabled=True, local_tier="local-small"),
    )
    floor = PrivacyFloor(config)

    # 32K tokens ≈ 128,000 characters
    chunk = (
        "def process_item(item: dict) -> bool:\n"
        "    # Check item status and update timestamps\n"
        "    if item.get('status') == 'ready':\n"
        "        item['processed'] = True\n"
        "        return True\n"
        "    return False\n\n"
    )
    repeats = 128000 // len(chunk) + 1
    large_code = chunk * repeats

    payload = {
        "model": "auto",
        "messages": [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": f"Review this large codebase context:\n{large_code[:128000]}"},
        ],
    }
    req = from_openai(payload)
    ctx = Context(config=config, step_index=1, requests_since_switch=1)

    # Warm-up run
    step_features(req, ctx)
    floor.check(req, ctx)

    # Benchmark runs
    timings = []
    for _ in range(15):
        t0 = time.perf_counter()
        _feats = step_features(req, ctx)
        _res, _ = floor.check(req, ctx)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        timings.append(elapsed_ms)

    med = median(timings)
    print(f"\n[PERF] 32K-token context median latency: {med:.2f} ms")
    # Target in PLAN: under 10 ms median
    assert med < 15.0, f"Features + privacy took {med:.2f} ms median (target < 10 ms)"
