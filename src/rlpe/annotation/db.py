"""SQLite event store and deterministic annotation-state replay."""

from __future__ import annotations

import json
import sqlite3
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

from .models import AnnotationEvent, AnnotationState, ApplyResult
from .validation import ensure_utf8_encodable

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    sha256 TEXT NOT NULL,
    page_count INTEGER NOT NULL,
    revision INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS annotation_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    document_id TEXT NOT NULL,
    aggregate_type TEXT NOT NULL,
    aggregate_id TEXT NOT NULL,
    operation TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    base_revision INTEGER NOT NULL,
    timestamp TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_document
    ON annotation_events(document_id, id);
"""

_AGGREGATE_FIELDS = {
    "specimen_card": "specimen_cards",
    "evidence": "evidence",
    "geo_context": "geo_contexts",
    "region": "regions",
    "text_anchor": "text_anchors",
}
_OPERATIONS = {"create", "update", "delete"}
_SCHEMA_LOCK = threading.Lock()


def open_db(path: Path) -> sqlite3.Connection:
    """Open the annotation database, creating its parent directory and schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        with _SCHEMA_LOCK:
            conn.executescript(SCHEMA)
            document_columns = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
            if "title" not in document_columns:
                try:
                    conn.execute("ALTER TABLE documents ADD COLUMN title TEXT NOT NULL DEFAULT ''")
                except sqlite3.OperationalError as exc:
                    if "duplicate column name" not in str(exc).lower():
                        raise
                    document_columns = {
                        row["name"] for row in conn.execute("PRAGMA table_info(documents)")
                    }
                    if "title" not in document_columns:
                        raise
            conn.commit()
    except Exception:
        conn.close()
        raise
    return conn


def _document_revision(conn: sqlite3.Connection, document_id: str) -> int:
    row = conn.execute(
        "SELECT revision FROM documents WHERE id = ?",
        (document_id,),
    ).fetchone()
    return int(row["revision"]) if row is not None else 0


def _aggregate_exists(
    conn: sqlite3.Connection,
    document_id: str,
    aggregate_type: str,
    aggregate_id: str,
) -> bool:
    rows = conn.execute(
        """
        SELECT operation
        FROM annotation_events
        WHERE document_id = ? AND aggregate_type = ? AND aggregate_id = ?
        ORDER BY id
        """,
        (document_id, aggregate_type, aggregate_id),
    )
    aggregates: dict[str, dict[str, Any]] = {}
    for row in rows:
        _apply_to_state(aggregates, aggregate_id, row["operation"], {})
    return aggregate_id in aggregates


def _event_matches(row: sqlite3.Row, event: AnnotationEvent) -> bool:
    stored_payload = json.dumps(
        json.loads(row["payload_json"]),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    event_payload = json.dumps(
        event.payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return (
        row["document_id"] == event.document_id
        and row["aggregate_type"] == event.aggregate_type
        and row["aggregate_id"] == event.aggregate_id
        and row["operation"] == event.operation
        and stored_payload == event_payload
        and row["base_revision"] == event.base_revision
        and row["timestamp"] == event.timestamp
    )


_TIMESTAMPED_AGGREGATES = {"specimen_card", "evidence", "geo_context"}


def _with_timestamp_defaults(event: AnnotationEvent) -> AnnotationEvent:
    """Normalize audit timestamps before idempotency comparison and storage."""
    if event.aggregate_type not in _TIMESTAMPED_AGGREGATES or event.operation == "delete":
        return event
    payload = deepcopy(event.payload)
    if event.operation == "create":
        payload.setdefault("created_at", event.timestamp)
        payload.setdefault("updated_at", event.timestamp)
    elif event.operation == "update":
        payload["updated_at"] = event.timestamp
    return event.model_copy(update={"payload": payload})


class BatchEventError(RuntimeError):
    """A batch failed after validating its first invalid event."""

    def __init__(self, result: ApplyResult) -> None:
        self.result = result
        super().__init__(result.error or "annotation batch failed")


def _apply_event_in_transaction(
    conn: sqlite3.Connection,
    event: AnnotationEvent,
    expected_revision: int,
    *,
    allow_missing_document: bool = True,
) -> ApplyResult:
    """Apply one event using the caller's open transaction."""
    ensure_utf8_encodable(event.model_dump(), field="annotation event")
    event = _with_timestamp_defaults(event)
    payload_json = json.dumps(
        event.payload,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    document = conn.execute(
        "SELECT revision FROM documents WHERE id = ?",
        (event.document_id,),
    ).fetchone()
    revision = int(document["revision"]) if document is not None else 0
    if document is None and not allow_missing_document:
        return ApplyResult(
            ok=False,
            revision=0,
            aggregate_id=event.aggregate_id,
            error="document_not_found",
        )

    existing = conn.execute(
        "SELECT * FROM annotation_events WHERE event_id = ?",
        (event.event_id,),
    ).fetchone()
    if existing is not None:
        if _event_matches(existing, event):
            return ApplyResult(
                ok=True,
                revision=int(existing["base_revision"]) + 1,
                aggregate_id=event.aggregate_id,
            )
        return ApplyResult(
            ok=False,
            revision=revision,
            aggregate_id=event.aggregate_id,
            error="event_id_conflict",
        )

    if expected_revision != revision or event.base_revision != revision:
        return ApplyResult(
            ok=False,
            revision=revision,
            aggregate_id=event.aggregate_id,
            error="stale_revision",
        )
    if event.aggregate_type not in _AGGREGATE_FIELDS:
        return ApplyResult(
            ok=False,
            revision=revision,
            aggregate_id=event.aggregate_id,
            error="unsupported_aggregate_type",
        )
    if event.operation not in _OPERATIONS:
        return ApplyResult(
            ok=False,
            revision=revision,
            aggregate_id=event.aggregate_id,
            error="invalid_operation",
        )

    aggregate_exists = _aggregate_exists(
        conn, event.document_id, event.aggregate_type, event.aggregate_id
    )
    if event.operation == "create" and aggregate_exists:
        return ApplyResult(
            ok=False,
            revision=revision,
            aggregate_id=event.aggregate_id,
            error="aggregate_already_exists",
        )
    if event.operation in {"update", "delete"} and not aggregate_exists:
        return ApplyResult(
            ok=False,
            revision=revision,
            aggregate_id=event.aggregate_id,
            error="aggregate_not_found",
        )

    next_revision = revision + 1
    if document is None:
        conn.execute(
            """
            INSERT INTO documents
                (id, filename, sha256, page_count, revision, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.document_id,
                "",
                "",
                0,
                next_revision,
                event.timestamp,
                event.timestamp,
            ),
        )
    else:
        conn.execute(
            "UPDATE documents SET revision = ?, updated_at = ? WHERE id = ?",
            (next_revision, event.timestamp, event.document_id),
        )

    conn.execute(
        """
        INSERT INTO annotation_events
            (event_id, document_id, aggregate_type, aggregate_id, operation,
             payload_json, base_revision, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event.event_id,
            event.document_id,
            event.aggregate_type,
            event.aggregate_id,
            event.operation,
            payload_json,
            event.base_revision,
            event.timestamp,
        ),
    )

    return ApplyResult(ok=True, revision=next_revision, aggregate_id=event.aggregate_id)


def apply_event(
    conn: sqlite3.Connection,
    event: AnnotationEvent,
    expected_revision: int,
    *,
    allow_missing_document: bool = True,
) -> ApplyResult:
    """Append one event atomically, enforcing revision and event-id idempotency."""
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        return _apply_event_in_transaction(
            conn,
            event,
            expected_revision,
            allow_missing_document=allow_missing_document,
        )


def apply_events_batch(
    conn: sqlite3.Connection,
    events: list[AnnotationEvent],
    expected_revision: int,
    *,
    allow_missing_document: bool = True,
) -> list[ApplyResult]:
    """Append events in one transaction, rolling back the whole batch on failure."""
    results: list[ApplyResult] = []
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        for event in events:
            result = _apply_event_in_transaction(
                conn,
                event,
                expected_revision,
                allow_missing_document=allow_missing_document,
            )
            if not result.ok:
                raise BatchEventError(result)
            results.append(result)
            expected_revision = _document_revision(conn, event.document_id)
    return results


def _apply_to_state(
    aggregates: dict[str, dict[str, Any]],
    aggregate_id: str,
    operation: str,
    payload: dict[str, Any],
) -> None:
    if operation == "create":
        aggregates[aggregate_id] = payload
    elif operation == "update":
        updated = dict(aggregates.get(aggregate_id, {}))
        updated.update(payload)
        aggregates[aggregate_id] = updated
    elif operation == "delete":
        aggregates.pop(aggregate_id, None)


def load_state(conn: sqlite3.Connection, document_id: str) -> AnnotationState:
    """Replay a document's events from one consistent SQLite read snapshot."""
    conn.execute("SAVEPOINT annotation_state_snapshot")
    try:
        state = AnnotationState(
            document_id=document_id,
            revision=_document_revision(conn, document_id),
        )
        rows = conn.execute(
            """
            SELECT aggregate_type, aggregate_id, operation, payload_json
            FROM annotation_events
            WHERE document_id = ?
            ORDER BY id
            """,
            (document_id,),
        )
        for row in rows:
            field = _AGGREGATE_FIELDS.get(row["aggregate_type"])
            if field is None:
                continue
            aggregates: dict[str, dict[str, Any]] = getattr(state, field)
            _apply_to_state(
                aggregates,
                row["aggregate_id"],
                row["operation"],
                json.loads(row["payload_json"]),
            )
        return state
    finally:
        conn.execute("RELEASE SAVEPOINT annotation_state_snapshot")


def load_events(conn: sqlite3.Connection, document_id: str) -> list[AnnotationEvent]:
    """Load a document's events in database insertion order from one snapshot."""
    conn.execute("SAVEPOINT annotation_events_snapshot")
    try:
        rows = conn.execute(
            """
            SELECT event_id, document_id, aggregate_type, aggregate_id, operation,
                   payload_json, base_revision, timestamp
            FROM annotation_events
            WHERE document_id = ?
            ORDER BY id
            """,
            (document_id,),
        )
        return [
            AnnotationEvent(
                event_id=row["event_id"],
                document_id=row["document_id"],
                aggregate_type=row["aggregate_type"],
                aggregate_id=row["aggregate_id"],
                operation=row["operation"],
                payload=json.loads(row["payload_json"]),
                base_revision=row["base_revision"],
                timestamp=row["timestamp"],
            )
            for row in rows
        ]
    finally:
        conn.execute("RELEASE SAVEPOINT annotation_events_snapshot")
