"""Store tests: 100 requests produce 100 decision rows is the Phase 0 acceptance test."""

from router.core.types import Decision
from router.store.sqlite import DecisionStore


def _decision(model: str = "qwen2.5-coder:3b", source: str = "fallback") -> Decision:
    return Decision(
        model=model,
        tier="local-small",
        source=source,
        reason="no rule fired; using the default tier",
        confidence=None,
        features={"context_tokens": 5, "has_tools": False},
    )


def test_start_and_finish_write_one_complete_row(tmp_path) -> None:
    store = DecisionStore(tmp_path / "router.db")
    did = store.start_decision(_decision(source="rules"), session_id="s1", api_format="openai")
    assert store.count() == 1
    store.finish_decision(did, 10, 5, 0.0, 12.5)
    row = store.get(did)
    assert row["chosen_model"] == "qwen2.5-coder:3b"
    assert row["source"] == "rules"
    assert row["reason"].strip()
    assert row["prompt_tokens"] == 10
    assert row["completion_tokens"] == 5
    assert row["latency_ms"] == 12.5
    assert row["error"] is None
    store.close()


def test_hundred_requests_create_hundred_rows(tmp_path) -> None:
    store = DecisionStore(tmp_path / "router.db")
    for i in range(100):
        store.start_decision(_decision(), session_id=f"s{i % 7}", api_format="openai")
    assert store.count() == 100
    store.close()


def test_features_snapshot_round_trips(tmp_path) -> None:
    store = DecisionStore(tmp_path / "router.db")
    did = store.start_decision(_decision(), session_id=None, api_format="openai")
    import json

    feats = json.loads(store.get(did)["features_json"])
    assert feats == {"context_tokens": 5, "has_tools": False}
    store.close()


def test_session_query_returns_only_that_session(tmp_path) -> None:
    store = DecisionStore(tmp_path / "router.db")
    for sid in ("a", "b", "a", "a"):
        store.start_decision(_decision(), session_id=sid, api_format="openai")
    rows = list(store.last(20, session_id="a"))
    assert len(rows) == 3
    assert {r["session_id"] for r in rows} == {"a"}
    store.close()


def test_errored_request_is_still_one_row(tmp_path) -> None:
    store = DecisionStore(tmp_path / "router.db")
    did = store.start_decision(_decision(), session_id="x", api_format="openai")
    store.finish_decision(did, None, None, 0.0, 3.2, error="upstream unavailable: timeout")
    row = store.get(did)
    assert "timeout" in row["error"]
    assert row["prompt_tokens"] is None
    store.close()
