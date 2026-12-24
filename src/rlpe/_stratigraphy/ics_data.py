"""Ics Data helpers for ``rlpe.stratigraphy``."""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Local ICS chart (subset).  Each row has:
#   - name:  English name (also the canonical key)
#   - cn:    Chinese name
#   - rank:  "eon" | "era" | "period" | "epoch" | "age"  (ICS term)
#   - parent: name of the parent rank (or None for "phanerozoic")
#   - ma_top / ma_base:  approximate age in Ma (top = young, base = old)
# ---------------------------------------------------------------------------
from ._ics_rows_a import _ICS_ROWS_A
from ._ics_rows_b import _ICS_ROWS_B

_ICS_ROWS: list[dict[str, Any]] = [*_ICS_ROWS_A, *_ICS_ROWS_B]


# Build lookups
def _build_index() -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for row in _ICS_ROWS:
        for key in (row["name"], row["name"].lower(), row["cn"]):
            idx.setdefault(key, row)
    return idx


ICS_INDEX: dict[str, dict[str, Any]] = _build_index()
ICS_BY_PARENT: dict[str, list[dict[str, Any]]] = {}
for _row in _ICS_ROWS:
    p = _row["parent"]
    if p:
        ICS_BY_PARENT.setdefault(p, []).append(_row)
