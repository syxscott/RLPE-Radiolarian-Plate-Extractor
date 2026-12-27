from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest

from rlpe.annotation import db
from rlpe.annotation.models import AnnotationEvent


def event(event_id: str, aggregate_id: str, base_revision: int) -> AnnotationEvent:
    return AnnotationEvent(
        event_id=event_id,
        document_id="doc1",
        aggregate_type="region",
        aggregate_id=aggregate_id,
        operation="create",
        payload={"page_id": "p4", "normalized_bbox": [0.1, 0.1, 0.2, 0.2]},
        base_revision=base_revision,
        timestamp="2026-12-26T00:00:00Z",
    )


def test_batch_applies_two_events_atomically(tmp_path: Path) -> None:
    conn = db.open_db(tmp_path / "annotations.db")
    try:
        results = db.apply_events_batch(
            conn,
            [event("e1", "r1", 0), event("e2", "r2", 1)],
            expected_revision=0,
        )

        assert [result.revision for result in results] == [1, 2]
        assert db.load_state(conn, "doc1").revision == 2
        assert conn.execute("SELECT COUNT(*) FROM annotation_events").fetchone()[0] == 2
    finally:
        conn.close()


def test_batch_rolls_back_when_second_event_is_stale(tmp_path: Path) -> None:
    conn = db.open_db(tmp_path / "annotations.db")
    try:
        with pytest.raises(db.BatchEventError) as exc_info:
            db.apply_events_batch(
                conn,
                [event("e1", "r1", 0), event("e2", "r2", 5)],
                expected_revision=0,
            )

        assert exc_info.value.result.error == "stale_revision"
        assert exc_info.value.result.revision == 1
        assert conn.execute("SELECT COUNT(*) FROM annotation_events").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
    finally:
        conn.close()


def test_batch_duplicate_event_id_is_idempotent(tmp_path: Path) -> None:
    conn = db.open_db(tmp_path / "annotations.db")
    try:
        results = db.apply_events_batch(
            conn,
            [event("e1", "r1", 0), event("e1", "r1", 0)],
            expected_revision=0,
        )

        assert [result.revision for result in results] == [1, 1]
        assert db.load_state(conn, "doc1").revision == 1
        assert conn.execute("SELECT COUNT(*) FROM annotation_events").fetchone()[0] == 1
    finally:
        conn.close()


def test_batch_validation_failure_rolls_back_earlier_events(tmp_path: Path) -> None:
    conn = db.open_db(tmp_path / "annotations.db")
    try:
        invalid = event("e2", "r2", 1)
        invalid.payload["nested"] = [{"value": float("nan")}]

        with pytest.raises(ValueError, match="Out of range float values"):
            db.apply_events_batch(
                conn,
                [event("e1", "r1", 0), invalid],
                expected_revision=0,
            )

        assert conn.execute("SELECT COUNT(*) FROM annotation_events").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
    finally:
        conn.close()
