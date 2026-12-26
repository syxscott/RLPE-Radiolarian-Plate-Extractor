import threading
from datetime import datetime
from pathlib import Path

import pytest

from rlpe.annotation.db import apply_event, load_state, open_db
from rlpe.annotation.models import AnnotationEvent


def assert_iso_timestamp(value: object) -> None:
    assert isinstance(value, str)
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    assert datetime.fromisoformat(normalized).tzinfo is not None


def make_event(
    event_id: str,
    *,
    document_id: str = "doc1",
    aggregate_type: str = "specimen_card",
    aggregate_id: str = "s1",
    operation: str = "create",
    payload: dict | None = None,
    base_revision: int = 0,
    timestamp: str = "2026-12-24T10:00:00Z",
) -> AnnotationEvent:
    return AnnotationEvent(
        event_id=event_id,
        document_id=document_id,
        aggregate_type=aggregate_type,
        aggregate_id=aggregate_id,
        operation=operation,
        payload=payload if payload is not None else {"rank": "species"},
        base_revision=base_revision,
        timestamp=timestamp,
    )


def test_apply_event_and_replay(tmp_path: Path):
    conn = open_db(tmp_path / "annotations.db")
    event = AnnotationEvent(
        event_id="e1",
        document_id="doc1",
        aggregate_type="specimen_card",
        aggregate_id="s1",
        operation="create",
        payload={"page_id": "p1", "region_id": "r1", "rank": "species"},
        base_revision=0,
        timestamp="2026-12-24T10:00:00Z",
    )
    result = apply_event(conn, event, expected_revision=0)
    assert result.ok
    assert result.revision == 1
    state = load_state(conn, "doc1")
    assert state.specimen_cards["s1"]["rank"] == "species"


def test_stale_revision_is_rejected(tmp_path: Path):
    conn = open_db(tmp_path / "annotations.db")
    event = AnnotationEvent(
        event_id="e1",
        document_id="doc1",
        aggregate_type="specimen_card",
        aggregate_id="s1",
        operation="create",
        payload={"rank": "species"},
        base_revision=0,
        timestamp="2026-12-24T10:00:00Z",
    )
    assert apply_event(conn, event, 0).ok
    stale = event.model_copy(update={"event_id": "e2", "base_revision": 0})
    result = apply_event(conn, stale, 0)
    assert not result.ok
    assert result.error == "stale_revision"


def test_event_base_revision_must_match_document_revision(tmp_path: Path):
    conn = open_db(tmp_path / "annotations.db")
    event = make_event("e1", base_revision=1)

    result = apply_event(conn, event, expected_revision=0)

    assert not result.ok
    assert result.error == "stale_revision"
    assert load_state(conn, "doc1").revision == 0


@pytest.mark.parametrize(
    ("aggregate_type", "state_field"),
    [
        ("specimen_card", "specimen_cards"),
        ("evidence", "evidence"),
        ("geo_context", "geo_contexts"),
        ("region", "regions"),
        ("text_anchor", "text_anchors"),
    ],
)
def test_replay_supports_all_aggregate_types(tmp_path: Path, aggregate_type: str, state_field: str):
    conn = open_db(tmp_path / "annotations.db")
    event = make_event(
        "e1",
        aggregate_type=aggregate_type,
        aggregate_id="a1",
        payload={"value": 7},
    )

    assert apply_event(conn, event, 0).ok
    state = load_state(conn, "doc1")

    aggregate = getattr(state, state_field)["a1"]
    if aggregate_type in {"specimen_card", "evidence", "geo_context"}:
        assert aggregate["created_at"] == aggregate["updated_at"] == event.timestamp
        assert_iso_timestamp(aggregate["created_at"])
        assert_iso_timestamp(aggregate["updated_at"])
        original_fields = {
            key: value
            for key, value in aggregate.items()
            if key not in {"created_at", "updated_at"}
        }
        assert original_fields == event.payload
    else:
        assert aggregate == event.payload


def test_update_merges_payload_and_delete_removes_aggregate(tmp_path: Path):
    conn = open_db(tmp_path / "annotations.db")
    create_timestamp = "2026-12-24T10:00:00Z"
    update_timestamp = "2026-12-24T11:00:00Z"
    assert apply_event(
        conn,
        make_event(
            "e1",
            payload={"rank": "species", "page_id": "p1"},
            timestamp=create_timestamp,
        ),
        0,
    ).ok

    updated = apply_event(
        conn,
        make_event(
            "e2",
            operation="update",
            payload={"rank": "genus"},
            base_revision=1,
            timestamp=update_timestamp,
        ),
        expected_revision=1,
    )
    state = load_state(conn, "doc1")
    assert updated.revision == 2
    assert state.specimen_cards["s1"] == {
        "rank": "genus",
        "page_id": "p1",
        "created_at": create_timestamp,
        "updated_at": update_timestamp,
    }
    assert_iso_timestamp(state.specimen_cards["s1"]["created_at"])
    assert_iso_timestamp(state.specimen_cards["s1"]["updated_at"])

    deleted = apply_event(
        conn,
        make_event("e3", operation="delete", payload={}, base_revision=2),
        expected_revision=2,
    )
    assert deleted.ok
    assert load_state(conn, "doc1").specimen_cards == {}


def test_duplicate_event_id_is_idempotent(tmp_path: Path):
    conn = open_db(tmp_path / "annotations.db")
    event = make_event("e1")

    first = apply_event(conn, event, 0)
    duplicate = apply_event(conn, event, 0)

    assert duplicate == first
    assert load_state(conn, "doc1").revision == 1
    assert conn.execute("SELECT COUNT(*) FROM annotation_events").fetchone()[0] == 1


def test_conflicting_event_id_is_rejected(tmp_path: Path):
    conn = open_db(tmp_path / "annotations.db")
    assert apply_event(conn, make_event("e1", payload={"rank": "species"}), 0).ok

    conflict = apply_event(conn, make_event("e1", payload={"rank": "genus"}), 0)

    assert not conflict.ok
    assert conflict.error == "event_id_conflict"
    assert load_state(conn, "doc1").revision == 1


def test_conflicting_event_id_distinguishes_boolean_and_number(tmp_path: Path):
    conn = open_db(tmp_path / "annotations.db")
    assert apply_event(conn, make_event("e1", payload={"value": True}), 0).ok

    conflict = apply_event(conn, make_event("e1", payload={"value": 1}), 0)

    assert not conflict.ok
    assert conflict.error == "event_id_conflict"
    assert load_state(conn, "doc1").revision == 1


def test_state_survives_reopen_and_documents_are_isolated(tmp_path: Path):
    path = tmp_path / "nested" / "annotations.db"
    conn = open_db(path)
    assert apply_event(conn, make_event("e1", payload={"rank": "species"}), 0).ok
    assert apply_event(conn, make_event("e2", document_id="doc2"), 0).ok
    conn.close()

    reopened = open_db(path)
    try:
        assert load_state(reopened, "doc1").specimen_cards["s1"]["rank"] == "species"
        assert load_state(reopened, "doc1").revision == 1
        assert load_state(reopened, "doc2").specimen_cards["s1"]["rank"] == "species"
        assert load_state(reopened, "doc2").revision == 1
    finally:
        reopened.close()


def test_load_state_uses_consistent_snapshot_during_concurrent_commit(tmp_path: Path):
    path = tmp_path / "annotations.db"
    setup = open_db(path)
    assert setup.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
    assert apply_event(setup, make_event("e1", payload={"rank": "species"}), 0).ok
    setup.close()

    reader = open_db(path)
    events_query_started = threading.Event()
    writer_finished = threading.Event()
    failures: list[BaseException] = []

    def trace(statement: str) -> None:
        normalized = " ".join(statement.lstrip().upper().split())
        if normalized.startswith(
            "SELECT AGGREGATE_TYPE, AGGREGATE_ID, OPERATION, PAYLOAD_JSON FROM ANNOTATION_EVENTS"
        ):
            events_query_started.set()
            if not writer_finished.wait(timeout=5):
                failures.append(TimeoutError("writer did not finish"))

    def commit_second_event() -> None:
        writer = None
        try:
            if not events_query_started.wait(timeout=5):
                raise TimeoutError("event query did not start")
            writer = open_db(path)
            result = apply_event(
                writer,
                make_event(
                    "e2",
                    operation="update",
                    payload={"rank": "genus"},
                    base_revision=1,
                ),
                expected_revision=1,
            )
            if not result.ok:
                raise AssertionError(result.error)
        except BaseException as exc:
            failures.append(exc)
        finally:
            if writer is not None:
                writer.close()
            writer_finished.set()

    reader.set_trace_callback(trace)
    thread = threading.Thread(target=commit_second_event)
    thread.start()
    try:
        state = load_state(reader, "doc1")
    finally:
        thread.join(timeout=5)
        reader.set_trace_callback(None)
        reader.close()

    assert not thread.is_alive()
    assert failures == []
    assert state.revision == 1
    assert state.specimen_cards["s1"]["rank"] == "species"

    current = open_db(path)
    try:
        latest = load_state(current, "doc1")
        assert latest.revision == 2
        assert latest.specimen_cards["s1"]["rank"] == "genus"
    finally:
        current.close()


def test_apply_event_rejects_nonfinite_payload_without_persisting(tmp_path: Path):
    conn = open_db(tmp_path / "annotations.db")
    try:
        event = make_event("e1")
        event.payload["nested"] = [{"value": float("inf")}]

        with pytest.raises(ValueError, match="Out of range float values"):
            apply_event(conn, event, expected_revision=0)

        assert conn.execute("SELECT COUNT(*) FROM annotation_events").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
    finally:
        conn.close()
