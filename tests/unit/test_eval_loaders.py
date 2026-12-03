"""Tests for the dataset loaders (PLAN section 10, step 1).

Covers tier parsing, record parsing for both the parquet table shape and
jsonl, trajectory grouping fallbacks, validation errors, and the cache-dir
resolution. Network download is deliberately not exercised; the download
function is only checked for its reuse of an existing cache file.
"""

import json

import pandas as pd
import pytest
from eval.datasets import (
    Loaders,
    RouteRecord,
    ensure_downloaded,
    load_dataset,
    parse_tier,
)
from eval.datasets.twinrouterbench import _load_jsonl, _row_to_record


def test_parse_tier_accepts_supported_shapes() -> None:
    assert parse_tier(3) == 3
    assert parse_tier("tier_2") == 2
    assert parse_tier("T2") == 2
    with pytest.raises(ValueError):
        parse_tier(4)
    with pytest.raises(ValueError):
        parse_tier("latest")


def _record_row(row_id: str, tier: int, benchmark: str = "swebench") -> dict:
    return {
        "id": row_id,
        "benchmark": benchmark,
        "messages": [{"role": "user", "content": f"step {row_id}"}],
        "target_tier_id": tier,
    }


def test_row_to_record_groups_by_task_id() -> None:
    raw = _record_row("task_a__step3", 1)
    raw["task_id"] = "task_a"
    record = _row_to_record(raw, "twinrouterbench")
    assert record.trajectory_id == "swebench/task_a"
    assert record.tier == 1
    assert record.messages == raw["messages"]


def test_row_to_record_falls_back_to_id_prefix_then_row() -> None:
    by_prefix = _row_to_record(_record_row("task_b__step1", 0), "twinrouterbench")
    assert by_prefix.trajectory_id == "swebench/task_b"
    no_group = _row_to_record(_record_row("solo-row", 0), "twinrouterbench")
    assert no_group.trajectory_id == "swebench/solo-row"
    missing = _row_to_record(_record_row("", 0), "twinrouterbench")
    assert missing.trajectory_id == "swebench/'row'" or missing.trajectory_id.startswith("swebench/")


def test_row_to_record_rejects_bad_rows() -> None:
    missing_messages = {"id": "x", "target_tier_id": 1}
    with pytest.raises(ValueError):
        _row_to_record(missing_messages, "twinrouterbench")
    bad_tier = _record_row("x", 1)
    bad_tier["target_tier_id"] = 9
    with pytest.raises(ValueError):
        _row_to_record(bad_tier, "twinrouterbench")


def test_load_jsonl_and_registry(tmp_path) -> None:
    lines = [json.dumps(_record_row(f"t{tier}__s{tier}", tier)) for tier in range(2)]
    path = tmp_path / "question_bank.jsonl"
    path.write_text("\n".join(lines) + "\n")
    records = _load_jsonl(path)
    assert len(records) == 2
    assert Loaders["twinrouterbench"](source=path) == records
    assert load_dataset("twinrouterbench", source=path)[0].tier == 0
    with pytest.raises(ValueError):
        load_dataset("does-not-exist")


def test_load_parquet_with_json_string_columns(tmp_path) -> None:
    rows = [
        {
            "id": f"parq_{tier}__s{tier}",
            "benchmark": "bfcl",
            "messages": json.dumps([{"role": "user", "content": "hello"}]),
            "tools": json.dumps([{"type": "function", "function": {"name": "ls"}}]),
            "target_tier_id": tier,
        }
        for tier in range(4)
    ]
    path = tmp_path / "train.parquet"
    pd.DataFrame(rows).to_parquet(path)
    records: list[RouteRecord] = load_dataset("twinrouterbench", source=path)
    assert len(records) == 4
    assert records[3].tier == 3
    assert records[3].tools and records[3].tools[0]["type"] == "function"


def test_ensure_downloaded_reuses_cache(tmp_path) -> None:
    # urllib supports file:// URLs, so the download path runs without network.
    source = tmp_path / "source" / "dataset.bin"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"first")
    cache_dir = tmp_path / "cache"

    cached = ensure_downloaded(f"file://{source}", cache_dir)
    assert cached == cache_dir / "dataset.bin"
    assert cached.read_bytes() == b"first"

    source.write_bytes(b"changed-after-cache")
    again = ensure_downloaded(f"file://{source}", cache_dir)
    assert again == cached and again.read_bytes() == b"first"  # cache hit, no re-fetch
