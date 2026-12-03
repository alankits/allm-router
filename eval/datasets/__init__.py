"""Benchmark dataset loaders for offline evaluation (PLAN section 10).

Downloads are cached *outside the repository* (default `~/.cache/allm-router/eval`,
override with `$ROUTER_EVAL_CACHE` or `--cache-dir`); never commit datasets.

Common record shape for every loader:

    RouteRecord(benchmark, id, trajectory_id, step_index, labels, messages, tools)

- `messages` is a plain OpenAI-format list of message dicts — exactly what
  `router.core.normalize.from_openai` consumes, so offline features match the
  live router's features (`eval/features.py` runs the same code).
- `labels.tier` is the verified benchmark tier 0-3: the cheapest tier that was
  sufficient for this step.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_TIER = 3


@dataclass
class RouteRecord:
    benchmark: str
    id: str
    trajectory_id: str
    step_index: int
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def tier(self) -> int:
        tier = self.extra.get("tier")
        if not isinstance(tier, int) or not 0 <= tier <= MAX_TIER:
            raise ValueError(f"record {self.id!r} has no valid tier label: {tier!r}")
        return tier


def parse_tier(raw: Any, record_id: str = "?") -> int:
    """Accept `target_tier_id` (0-3 ints), `target_tier` ("tier_2", "2", "t2")."""
    if isinstance(raw, bool):
        raise ValueError(f"record {record_id!r}: tier label must be an integer, got bool")
    if isinstance(raw, int):
        tier = raw
    elif isinstance(raw, str):
        text = raw.strip().lower()
        digits = "".join(ch for ch in text if ch.isdigit())
        if not digits:
            raise ValueError(f"record {record_id!r}: cannot parse tier label {raw!r}")
        tier = int(digits)
    else:
        raise ValueError(f"record {record_id!r}: unsupported tier label {raw!r}")
    if not 0 <= tier <= MAX_TIER:
        raise ValueError(f"record {record_id!r}: tier label {tier} outside 0-{MAX_TIER}")
    return tier


def default_cache_dir() -> Path:
    env = os.environ.get("ROUTER_EVAL_CACHE")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "allm-router" / "eval"


def _json_or(raw: Any) -> Any:
    """Nested fields in the HF table arrive as JSON strings; keep the rest.

    Free-form columns (`id`, `benchmark`, ...) are not JSON, so a failed parse
    returns the original value instead of raising. Structural columns
    (`messages`, `tools`) always parse; malformed data fails later, in
    `_row_to_record`, with a record id in the message.
    """
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def ensure_downloaded(url: str, cache_dir: Path, filename: str | None = None) -> Path:
    """Cache a remote dataset file in cache_dir; download only on first use."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / (filename or url.rsplit("/", 1)[-1].split("?")[0])
    if target.is_file() and target.stat().st_size > 0:
        return target
    tmp = target.with_suffix(target.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed, trusted dataset hosts
    tmp.replace(target)
    return target


Loaders: dict[str, Callable[..., list[RouteRecord]]] = {}


def register(name: str) -> Callable[[Callable[..., list[RouteRecord]]], Callable[..., list[RouteRecord]]]:
    def wrap(fn: Callable[..., list[RouteRecord]]) -> Callable[..., list[RouteRecord]]:
        Loaders[name] = fn
        return fn

    return wrap


def load_dataset(name: str, **kwargs: Any) -> list[RouteRecord]:
    if name not in Loaders:
        options = ", ".join(sorted(Loaders)) or "none registered"
        raise ValueError(f"unknown dataset {name!r}; available: {options}")
    return Loaders[name](**kwargs)


# Register the bundled loaders. Importing them here (rather than in user
# scripts) keeps `load_dataset` usable by name; imports are at the bottom to
# avoid the circular import (each loader module imports from eval.datasets).
from eval.datasets import twinrouterbench as _twinrouterbench  # noqa: E402, F401
