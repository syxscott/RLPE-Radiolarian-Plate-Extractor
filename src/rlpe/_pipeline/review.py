from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.pipeline")

from typing import Any


def flag_review(md: dict[str, Any], reason: str, *, hard: bool = False) -> None:
    """Mark a row for human review and record *reason* exactly once.

    Audit 2026-12-14 (pipeline_b P2-9): the same five-line
    ``setdefault + list() + in + append + write back`` dance was copy-pasted
    into ``_finalize_rows`` seven times, so any change to the flag contract had
    to be made in every copy. ``hard=True`` overrides an explicit
    ``needs_review=False`` for defects that make a row unusable without review;
    the default keeps an existing verdict so a later soft flag cannot downgrade
    an earlier decision.
    """
    if hard:
        md["needs_review"] = True
    else:
        md.setdefault("needs_review", True)
    reasons = list(md.get("review_reasons") or [])
    if reason not in reasons:
        reasons.append(reason)
    md["review_reasons"] = reasons



def is_non_species_stub_row(row: dict[str, Any]) -> bool:
    """True when *row* came from a non-plate vision path.

    Audit 2026-12-14 (pipeline_a P2-8): the species-aware GROBID fallback used
    to discard every row produced so far, including the geo-vision /
    schematic / range-chart stubs this pass had just paid LLM calls for.
    Those rows describe figures GROBID never re-examines, so they must survive
    the fallback.
    """
    meta = row.get("metadata") or {}
    if str(meta.get("extraction_source") or "") in _compat._NON_SPECIES_SOURCES:
        return True
    return str(row.get("panel_id") or "").startswith(_compat._NON_SPECIES_PANEL_PREFIXES)



def _correction_basename(value: object) -> str:
    """Return the file name of a panel path, tolerating URL forms.

    2026-12-14 (P2-10): the API carries a byte-identical copy of this helper
    and the two had to agree for a correction to mean the same thing live and
    on replay. One implementation now lives in ``rlpe.review_match``; this is
    a thin alias so existing call sites and tests keep working.
    """
    return _compat.correction_basename(value)
