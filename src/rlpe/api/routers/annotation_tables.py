"""Read-only table definition and specimen-match API routes."""

from __future__ import annotations

from contextlib import closing
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from ...annotation.db import load_state, open_db
from ...annotation.documents import get_db_path
from ...annotation.table_definitions import TableDefinition, match_table_rows
from ...annotation.table_definitions_data import TABLE_DEFINITIONS
from ..security import require_api_key

router = APIRouter()


class TableDefinitionsResponse(BaseModel):
    tables: list[dict[str, Any]]
    matches: dict[str, list[str]]
    pending: list[str]


def _serialize_table(table: TableDefinition) -> dict[str, Any]:
    return {
        "table_id": table.table_id,
        "title": table.title,
        "pages": list(table.pages),
        "columns": [
            {
                "key": column.key,
                "label": column.label,
                "bboxes": {str(page_no): list(bbox) for page_no, bbox in column.bboxes.items()},
            }
            for column in table.columns
        ],
        "rows": [
            {
                "source_label": row.source_label,
                "page_no": row.page_no,
                "bbox": list(row.bbox),
                "match_key": row.match_key,
            }
            for row in table.rows
        ],
        "legend": table.legend,
    }


@router.get(
    "/annotations/documents/{document_id}/tables",
    response_model=TableDefinitionsResponse,
)
def get_table_definitions(
    document_id: str,
    _auth: None = Depends(require_api_key),
):
    with closing(open_db(get_db_path())) as conn:
        document = conn.execute(
            "SELECT 1 FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if document is None:
            raise HTTPException(status_code=404, detail="document not found")
        state = load_state(conn, document_id)

    matches: dict[str, list[str]] = {}
    pending: list[str] = []
    pending_labels: set[str] = set()
    for table in TABLE_DEFINITIONS:
        table_matches = match_table_rows(table, state)
        matches.update(table_matches)
        for row in table.rows:
            candidates = table_matches.get(row.source_label, [])
            if row.match_key is None or len(candidates) != 1:
                if row.source_label not in pending_labels:
                    pending.append(row.source_label)
                    pending_labels.add(row.source_label)

    return TableDefinitionsResponse(
        tables=[_serialize_table(table) for table in TABLE_DEFINITIONS],
        matches=matches,
        pending=pending,
    )
