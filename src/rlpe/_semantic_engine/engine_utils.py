from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.semantic_engine")

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class _ThinkingFlagGate:
    """Reader/writer gate protecting ``backend.enable_thinking``.

    audit 2026-08-01 (D2): the retry path in ``_infer_text`` /
    ``_infer_vision`` temporarily flips ``backend.enable_thinking`` to
    ``False`` while holding ``_thinking_retry_lock``, but a *first*
    attempt on another worker thread read the flag lock-free — the
    backend itself reads ``self.enable_thinking`` when it builds its
    request kwargs. So worker A's paid first call could silently run
    with thinking disabled purely because worker B happened to be
    inside its retry window: no error, just a quietly degraded answer.

    Serialising every LLM call behind the retry lock would fix that but
    throw away worker concurrency (LLM vision calls are seconds long).
    Instead first attempts take the *read* side — many at a time,
    blocked only while a retry is actually in flight — and the retry
    path takes the *write* side (exclusive). Writers take priority over
    newly arriving readers so a steady stream of first calls can't
    starve the retry path.

    Both sides are reentrant for the owning thread (mirroring the
    ``RLock`` choice for ``_thinking_retry_lock``) so a backend that
    re-enters the engine from inside its own handler cannot deadlock.
    """

    def __init__(self) -> None:
        self._cond = _compat.Condition()
        # thread ident -> nesting depth, so the writer can ignore reads
        # held by itself when it waits for readers to drain.
        self._readers: dict[int, int] = {}
        self._writer_thread: int | None = None
        self._writer_depth = 0
        self._writers_waiting = 0

    @contextmanager
    def read(self) -> Iterator[None]:
        """Hold the shared side for the duration of a first-attempt call."""
        me = _compat.get_ident()
        with self._cond:
            while self._writer_thread not in (None, me) or (
                self._writer_thread is None and self._writers_waiting > 0
            ):
                self._cond.wait()
            self._readers[me] = self._readers.get(me, 0) + 1
        try:
            yield
        finally:
            with self._cond:
                depth = self._readers.get(me, 0) - 1
                if depth > 0:
                    self._readers[me] = depth
                else:
                    self._readers.pop(me, None)
                self._cond.notify_all()

    @contextmanager
    def write(self) -> Iterator[None]:
        """Hold the exclusive side across a save→flip→call→restore retry."""
        me = _compat.get_ident()
        with self._cond:
            self._writers_waiting += 1
            try:
                while self._writer_thread not in (None, me) or (
                    self._writer_thread is None and any(tid != me for tid in self._readers)
                ):
                    self._cond.wait()
            finally:
                self._writers_waiting -= 1
            self._writer_thread = me
            self._writer_depth += 1
        try:
            yield
        finally:
            with self._cond:
                self._writer_depth -= 1
                if self._writer_depth == 0:
                    self._writer_thread = None
                self._cond.notify_all()



def _validate_ma_range(record: dict[str, Any]) -> dict[str, Any]:
    """Validate that ``ma_top < ma_base`` (younger = smaller Ma).

    Audit 2026-08-19 Phase 2b M-13: Ma conventions in stratigraphy
    follow *younger-up*: ma_top (top of section) is the younger
    boundary, ma_base is the older boundary, so numerically
    ``ma_top < ma_base``. The vision LLM occasionally flips this
    (e.g. reads a chart with old-at-top axis convention and emits
    ``ma_top > ma_base``) — but our schema contract is fixed. We
    can't auto-fix (we don't know which number is the truth), so we
    null out both fields and warn so the caller can fall back to
    caption-text regex or PBDB lookup.

    Mutates ``record`` in place; returns the same object for chaining.
    """
    top = record.get("ma_top")
    base = record.get("ma_base")
    if top is None or base is None:
        return record
    try:
        top_f = float(top)
        base_f = float(base)
    except (TypeError, ValueError):
        return record
    if top_f > base_f:
        _compat.logger.warning(
            "Invalid Ma range in biozone: ma_top=%s > ma_base=%s; setting both to null",
            top,
            base,
        )
        record["ma_top"] = None
        record["ma_base"] = None
        # ma_mid is meaningless when the range is invalid — clear it
        # too so callers don't carry a phantom midpoint.
        record.pop("ma_mid", None)
    return record



def _normalize_ma_pair(record: dict[str, Any]) -> dict[str, Any]:
    """Auto-swap ``ma_top`` and ``ma_base`` when the LLM emits an inverted range.

    Phase 6D audit 2026-08-19 NIT-3: ICZN / stratigraphic convention is
    ``ma_top < ma_base`` (younger = smaller Ma, top of section is the
    younger boundary). The vision LLM occasionally emits the inverted
    range — e.g. reads a stratigraphic column with old-at-top axis
    convention and reports ``ma_top=100, ma_base=50`` (thinking that
    "top" means the visually upper label on the figure rather than
    the stratigraphically younger boundary).

    The previous :func:`_validate_ma_range` helper nulled both fields
    on inversion, which threw away data we could have salvaged. This
    helper AUTO-SWAPS the values so the schema contract is preserved
    with no information loss. The schema layer
    (:class:`rlpe.schema_models.GeologyLinkRecord`) already accepts
    ``None`` for the raw pair, so callers that prefer strict null-on-
    violation can keep using :func:`_validate_ma_range`; callers that
    prefer auto-fix should chain ``_normalize_ma_pair`` BEFORE
    :func:`_validate_ma_range` so the swap happens first.

    Mutates ``record`` in place; returns the same object for chaining.
    """
    top = record.get("ma_top")
    base = record.get("ma_base")
    if top is None or base is None:
        return record
    try:
        top_f = float(top)
        base_f = float(base)
    except (TypeError, ValueError):
        return record
    if top_f > base_f:
        _compat.logger.warning(
            "Ma range inverted (ma_top=%r > ma_base=%r); auto-swapping",
            top,
            base,
        )
        record["ma_top"] = base_f
        record["ma_base"] = top_f
        # ma_mid is the midpoint of the pair; if it was provided we
        # assume the LLM got the midpoint right (since the midpoint of
        # (a, b) equals the midpoint of (b, a)) and leave it untouched.
        # If the LLM only emitted ma_top / ma_base and we compute ma_mid
        # downstream, that code uses the (now swapped) fields anyway.
    return record
