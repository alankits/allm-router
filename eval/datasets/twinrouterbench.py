"""TwinRouterBench static track loader (PLAN section 10).

Source: Amorph/TwinRouterBench on Hugging Face — 970 router-visible step
prefixes from 520 trajectories across five benchmark sources, each labelled
with a verified tier 0-3 (Apache-2.0). The HF table `data/train.parquet`
stores nested fields (`messages`, optional tool schemas) as JSON strings;
`question_bank.jsonl` carries the same tier-only records.

Handled columns: `id`, `benchmark`, `messages` (str or list), optional
`tools`, `target_tier_id` / `target_tier` (labels, no model IDs by design),
`task_id` / `step_index` when present. The trajectory group for the leakage-
safe CV split is `task_id` when given, else the id prefix before the last
`__`, else a per-row fallback (benchmark/id).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.datasets import (
    Loaders,
    RouteRecord,
    _json_or,
    default_cache_dir,
    ensure_downloaded,
    parse_tier,
    register,
)

HF_PARQUET_URL = "https://huggingface.co/datasets/Amorph/TwinRouterBench/resolve/main/data/train.parquet"
HF_JSONL_URL = "https://huggingface.co/datasets/Amorph/TwinRouterBench/resolve/main/question_bank.jsonl"
NAME = "twinrouterbench"


def trajectory_of(raw_id: Any, benchmark: str, raw: dict[str, Any]) -> str:
    for key in ("task_id", "trajectory_id"):
        value = raw.get(key)
        if isinstance(value, (str, int)) and str(value):
            return f"{benchmark}/{value}"
    text = str(raw_id or "")
    if "__" in text:
        return f"{benchmark}/{text.rsplit('__', 1)[0]}"
    return f"{benchmark}/{text or 'row'}"  # no grouping info: every row is its own group


def _row_to_record(raw: dict[str, Any], source: str) -> RouteRecord:
    record_id = str(raw.get("id", ""))
    messages = raw.get("messages")
    if not isinstance(messages, list):
        raise ValueError(f"record {record_id!r}: 'messages' must be a list, got {type(messages).__name__}")
    tools = raw.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise ValueError(f"record {record_id!r}: 'tools' must be a list or null")
    tier = parse_tier(raw.get("target_tier_id", raw.get("target_tier")), record_id)
    benchmark = str(raw.get("benchmark") or source)
    step_raw = raw.get("step_index", raw.get("step"))
    try:
        step_index = int(step_raw) if step_raw is not None else 0
    except (TypeError, ValueError) as exc:
        raise ValueError(f"record {record_id!r}: bad step_index {step_raw!r}") from exc
    return RouteRecord(
        benchmark=benchmark,
        id=record_id,
        trajectory_id=trajectory_of(raw.get("id"), benchmark, raw),
        step_index=step_index,
        messages=messages,
        tools=tools or None,
        extra={
            "tier": tier,
            "target_tier": raw.get("target_tier"),
            "benchmark_version": raw.get("benchmark_version"),
        },
    )


def _load_parquet(path: Path) -> list[RouteRecord]:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - env without the eval group
        raise RuntimeError("pandas is required: install the project's eval dependency group") from exc
    try:
        frame = pd.read_parquet(path)
    except ImportError as exc:  # pragma: no cover - missing parquet engine
        raise RuntimeError("a parquet engine (pyarrow) is required to read this dataset") from exc
    records: list[RouteRecord] = []
    for row in frame.to_dict(orient="records"):
        raw = {key: _json_or(value) for key, value in row.items()}
        records.append(_row_to_record(raw, NAME))
    return records


def _load_jsonl(path: Path) -> list[RouteRecord]:
    records: list[RouteRecord] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_no}: invalid JSONL line") from exc
            records.append(_row_to_record(raw, NAME))
    return records


@register(NAME)
def load_twinrouterbench(
    source: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> list[RouteRecord]:
    """Load the static track from a local file/dir, or the HF copy (cached)."""
    if source is not None:
        path = Path(source)
    else:
        cache = Path(cache_dir) if cache_dir else default_cache_dir()
        path = ensure_downloaded(HF_PARQUET_URL, cache / NAME)
    if path.is_dir():
        candidates = [path / "train.parquet", *sorted(path.glob("*.parquet")), path / "question_bank.jsonl"]
        path = next((c for c in candidates if c.is_file()), path)
    records = (
        _load_jsonl(path) if path.suffix in {".jsonl", ".json"} else _load_parquet(path)
    )
    if not records:
        raise ValueError(f"{path}: dataset file contains no records")
    return records
Loaders.setdefault(NAME, load_twinrouterbench)
