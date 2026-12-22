"""Labels helpers for ``rlpe.association``."""

from __future__ import annotations

import re
from functools import lru_cache

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from . import _compat


def _label_sort_key(label: str) -> tuple[int, int, str]:
    """Sort panel labels like "1", "2", ..., "10", "A", "B".

    Pure-numeric labels sort by their integer value; alphabetic labels
    sort after numerics (alphabet labels are usually figure-level markers
    that come after numbered sub-panels).

    Audit 2026-09-01 BL-24: the previous implementation returned
    ``(0, "")`` for *every* numeric label, which under stable sort meant
    ``["10", "1", "2", "11"]`` sorted in *insertion* order rather than
    numeric order — panels 10/11 came *before* panels 1/2 in the
    caption-pair scan, mismatching the in-plate visual order and
    inflating image-verified F1 by counting off-by-one matches as
    positives. Encode the integer value into the sort tuple.

    Audit 2026-09-04 (CI regression fix): return a 3-tuple
    ``(rank, int_val, raw)`` so all pure-digit labels share rank 0
    but still sort by their integer value, while all alpha labels
    share rank 1 and sort lexicographically. Stable sort + the
    integer discriminator fixes the ``[9, 10, 1, 2]``-vs-correct-
    ``[1, 2, 9, 10]`` ordering bug without breaking the existing
    numeric-vs-alpha separation.
    """
    s = str(label).strip()
    if s.isdigit():
        try:
            return (0, int(s), "")
        except ValueError:
            return (0, 0, "")
    return (1, 0, s)


@lru_cache(maxsize=8192)
def _normalize_panel_label(label: str | None) -> str | None:
    """Normalise a panel label so OCR misreads don't break caption lookup.

    Audit 2026-09-01 (PERF-9): wrapped in ``lru_cache`` because the
    same panel labels recur across every panel / figure / paper
    (typical paper: 200 panels × 5 candidate labels = 1000 calls).
    Cache size 8192 covers a 4000-panel paper with the typical
    dup-ratio. The function is pure (input → output) so caching is
    safe.

    Three normalisations:
      1. Strip leading zeros ("00" → "0", "04" → "4") — PaddleOCR commonly
         reads "3" as "03" or "0" as "00" when the glyph is small.
      2. Strip trailing zero-padding for double-digit OCR ("30" misread
         of "3" stays as "3" if "3" is in the pair_lookup). The
         caller decides whether to keep or drop by trying both forms.
      3. Phase 62 Plan 5 (Bug 5.10): recover from digit+letter+single-
         trailing-digit OCR misreads ("3a0" → "3a", "12b5" → "12b").
         A trailing single digit on an otherwise-valid digit+letter
         label is almost always OCR noise (the next character's
         glyph has bled into the OCR window); strip it. Multi-digit
         trailing ("3a00") is left as-is — too ambiguous to recover.

    Returns the cleanest single label (or None for empty input).
    """
    if label is None:
        return None
    s = str(label).strip()
    if not s:
        return None
    # Phase 62 Plan 5 (Bug 5.10): digit + letter + single trailing
    # digit OCR misread → strip the trailing digit. We require the
    # base (without trailing digit) to look like a valid panel
    # label shape so we never silently produce garbage.
    #
    # Audit 2026-09-01 BL-25: the existing fallback only handled
    # ``<digit><letter><digit>`` (3 chars, e.g. "A04"). Real OCR
    # produces 4-character shapes like "A04", "B07", "10A" (where
    # the trailing digit can be paired with multiple letters/digits).
    # Generalise to "strip trailing digit iff the stripped base is a
    # valid panel label".
    while len(s) >= 3 and s[-1].isdigit():
        candidate = s[:-1]
        # Only strip if the candidate shape is itself a panel label
        # we recognise (digits+letters / letter+digit / letter+letter).
        # 2026-10-25 (round-6 P2): a PURE-DIGIT candidate never strips —
        # three-digit panel labels are legal ("100" was truncated to
        # "10", re-keying the row onto panel 10), while the OCR-misread
        # shapes this loop exists for are letter-bearing ("A04b").
        if candidate.isalpha() or (
            _compat._LOOKS_LIKE_LABEL(candidate) and not candidate.isdigit()
        ):
            s = candidate
        else:
            break
    # Don't normalise alphabetic labels ("A", "B" stay as-is).
    if not s.isdigit():
        return s
    return str(int(s))  # "00" → "0", "04" → "4", "3" → "3"


# Helper for BL-25 — ``_normalize_panel_label`` stripping loop. A
# string "looks like" a panel label if it matches the same shape regex
# used by ``is_valid_panel_label``: pure letter / pure digit /
# digit+letter / letter+digit. We deliberately keep this minimal so
# the loop terminates quickly on garbage input.
_LABEL_SHAPE_FOR_STRIP = re.compile(r"^[A-Za-z]?[A-Za-z0-9]{0,3}$")


def _LOOKS_LIKE_LABEL(s: str) -> bool:
    return bool(_compat._LABEL_SHAPE_FOR_STRIP.match(s))


def is_valid_panel_label(label: str | None) -> bool:
    """Validate that a panel label is safe to emit as a new panel_id.

    Rejects empty strings, non-string values, and strings whose shape
    is NOT a plausible panel id. The pipeline uses this gate in the
    LLM-first hybrid enrichment and the image-OCR override to avoid
    inserting OCR noise (``ean`` / ``L`` / ``P1`` / ``foo`` / ``,1``)
    or caption fragments (``Figure`` / ``Plate`` / ``251.90``) into
    the canonical panel list, which would collide with real labels
    via positional fallback (N10-class drift).

    Accepted shapes (mirrors ``_extract_panel_labels_from_caption``
    in ``local_pdf_parser.py`` so caption-derived and OCR-derived
    labels share the same shape contract):

      * single uppercase A–H  — figure-level decorative marker, e.g. "(A)"
      * digit with optional trailing [a-z]  — e.g. "1", "2a", "12b"

    A 16-char length cap remains as a backstop against caption fragments.
    """
    if not label:
        return False
    if not isinstance(label, str):
        return False
    s = label.strip()
    if not s:
        return False
    # Reject overly long labels; they are almost certainly
    # caption-text fragments, not panel ids.
    if len(s) > 16:
        return False
    # Shape gate: A-H marker OR 1-3 digits with optional single trailing
    # lowercase letter. Anything else is OCR noise / caption fragment.
    # Capped at 3 digits because real plates don't carry > 50 panels
    # and OCR often mistakes scale-bar numbers like "100 µm", "200 µm"
    # for panel ids if the " µm" suffix is dropped by the OCR engine
    # (Feng_2006 audit: scale-bar text "100" → 5-digit panel_id "86500"
    # leaked through when the digit pattern had no length cap).
    return bool(_compat._PANEL_LABEL_SHAPE.match(s))


# Compiled once at import time. Anchored fullmatch is enforced by
# using ``re.match`` with explicit ^/$ in the pattern below.
# Audit Bug 2: reject leading zeros (e.g. "007", "04") so the
# function's contract is self-consistent even when called on a
# label that has NOT been pre-normalized. ``[1-9]\d*`` matches
# "1", "12", "123" but not "0", "00", "007". The single "0"
# case is handled by the digit+letter optional: panel_id="0"
# is normalized to "0" by _normalize_panel_label and is a
# legitimate panel index in some papers, so we accept it here.
#
# Audit 2026-09-01 BL-26: the previous regex ``[1-9]\d{0,2}[a-z]?``
# accepted "10a" but rejected "0a" — even though some Triassic
# papers use "0a" / "0b" for transitional panels at the top of a
# plate. Add an explicit ``0[a-z]?`` branch so the validation shape
# is consistent for panel 0 across papers.
_PANEL_LABEL_SHAPE = re.compile(r"^(?:[A-H]|[1-9]\d{0,2}[a-z]?|0[a-z]?|0)$")


_PANEL_METADATA_KEYS = (
    "printed_panel_id",
    "image_panel_id",
    "caption_panel_id",
    "panel_id_source",
    "label_region_ocr",
    "label_region_picked",
    "label_region_fallback",
    "panel_ocr_text",
    "panel_ocr_token_count",
)


def _panel_metadata(
    panel: _compat.PanelCandidate, **base_meta: _compat.Any
) -> dict[str, _compat.Any]:
    """Build MatchResult metadata from association metadata plus
    selected panel-level OCR diagnostics.

    ``pipeline.py`` attaches image-OCR evidence to ``PanelCandidate.metadata``
    before calling ``match_panels``. ``MatchResult`` is a separate dataclass,
    so those keys must be explicitly propagated here or exported
    ``PanelRecord.printed_panel_id`` will stay null.

    2026-10-23 (B6): every row stamped ``bbox_semantics="corners"`` —
    ``_panel_bbox_corners`` above converts the PanelCandidate's
    (x, y, w, h) bbox to [x1, y1, x2, y2] before constructing the
    MatchResult, so consumers no longer have to guess the coordinate
    convention from the numbers (the xywh/xyxy mix-up that corrupted
    the 09-26 export happened precisely because nothing declared the
    semantics).
    """
    out = dict(base_meta)
    out.setdefault("bbox_semantics", "corners")
    pmeta = panel.metadata or {}
    for key in _compat._PANEL_METADATA_KEYS:
        if key in pmeta and key not in out:
            out[key] = pmeta[key]
    return out


def _label_in_pair_lookup(label: str | None, pair_lookup: dict[str, str]) -> str | None:
    """Try the label, then its leading-zero-stripped form, against
    ``pair_lookup``. Returns the matching key (the value is then
    ``pair_lookup[matched]``) or None.

    Without this fallback, OCR misreads like "00" never match the
    caption's "0" key and the panel gets species=None for no good
    reason. With it, we tolerate the common "leading-zero" OCR error.
    """
    if not label:
        return None
    if label in pair_lookup:
        return label
    norm = _compat._normalize_panel_label(label)
    if norm and norm in pair_lookup:
        return norm
    return None


def _add_label_base_aliases(cp: _compat.Any, pair_lookup: dict[str, str]) -> None:
    """For a caption pair whose labels include letter-suffixed entries
    like ``"14b"``, also index the species under the bare base number
    ``"14"``. This rescues OCR misreads that drop the trailing letter
    (panel labelled ``14`` on the figure but the caption key is
    ``14b``) — a common case in Bandini/Pouille plates where the last
    sub-figure of a range is the only one with the suffix.
    """
    sp = getattr(cp, "species", None)
    if not sp:
        return
    for lbl in getattr(cp, "labels", None) or []:
        if not lbl:
            continue
        m = _compat.re.match(r"^(\d+)([a-z])$", str(lbl))
        if m:
            base = m.group(1)
            # Only add the bare base if no other species owns it
            # (the LLM/regex parser should have already given the same
            # species the base number when expanding a range, but
            # deduplicate defensively).
            if base not in pair_lookup:
                pair_lookup[base] = sp


def deduplicate_panels_nms(
    panels: list,
    iou_threshold: float = 0.6,
    label_match: bool = True,
) -> list:
    """NMS-style merge of near-duplicate panel detections.

    Two panels are duplicates if:
      * their bboxes have IoU >= ``iou_threshold`` AND
      * either (``label_match`` is False) OR their normalised labels are
        equal (or both have no label).

    When duplicates are found, the panel with the higher score is kept.
    The kept panel's score is bumped by +0.02 if it had a label and the
    dropped panel had the same label (signals "this is the real one,
    confirmed by OCR").

    This is the second-pass dedup that runs AFTER the segmenter's
    intra-method dedup. The segmenter removes exact-overlap boxes from
    a single method (e.g. SAM2 vs OpenCV), but doesn't catch
    cross-method duplicates (e.g. SAM2 returns the full specimen and
    OpenCV enhanced returns the same specimen split into two boxes).
    """
    if not panels:
        return []
    kept: list = []
    # Sort by score descending so the highest-confidence panel wins
    for panel in sorted(panels, key=lambda p: p.score, reverse=True):
        is_dup = False
        for k in kept:
            iou = _compat._iou(panel.bbox, k.bbox)
            if iou < iou_threshold:
                continue
            if label_match:
                pl = _compat._normalize_panel_label(panel.panel_id)
                kl = _compat._normalize_panel_label(k.panel_id)
                if pl != kl:
                    # Different labels with strong overlap is rare
                    # (one is probably the right one); keep both but
                    # the higher-scored one wins the slot.
                    continue
            is_dup = True
            break
        if is_dup:
            continue
        kept.append(panel)
    # Sort by bbox y then x for downstream display
    kept.sort(key=lambda p: (p.bbox[1], p.bbox[0]))
    return kept


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1, union)


def label_tokens_from_ocr(tokens: list[_compat.OCRToken]) -> list[_compat.OCRToken]:
    out: list[_compat.OCRToken] = []
    for tok in tokens:
        text = tok.text.strip()
        if _compat._SINGLE_UPPER.fullmatch(text) or _compat._SINGLE_DIGITS.fullmatch(text):
            out.append(tok)
    return out


def assign_panels_to_labels(
    panels: list[_compat.PanelCandidate], labels: list[str], ocr_tokens: list[_compat.OCRToken]
) -> list[str | None]:
    """Assign each panel a textual label ("1", "2", ... or "A", "B", ...).

    Priority:
      1. ``panel.panel_id`` if it's a non-empty plain label (set by SAM2
         detection or by classical CV with text-OCR hints).
      2. The first element of ``labels`` (caption-derived) that no panel
         has consumed yet — never a label another panel already holds.
      3. OCR text tokens on the panel (also skipped when already used).

    The previous implementation always used ``labels[i]``, which
    re-shuffled labels whenever the panel order didn't exactly match the
    order the labels appeared in the caption (e.g. labels extracted from
    ``DP2/8024`` or other DP catalog numbers). Using panel_id directly
    fixes the common "panel N gets the wrong species" failure mode.

    All label assignments go through ``_normalize_panel_label`` so that
    OCR misreads like "00" (for "0") and "04" (for "4") are flattened
    back to the canonical "0" / "4" form before any caption lookup.
    """
    if not panels:
        return []
    if not labels:
        ocr_labels = [tok.text.strip() for tok in _compat.label_tokens_from_ocr(ocr_tokens)]
        labels = ocr_labels
    # P1 2026-12-14: reserve every explicit, valid ``panel_id`` BEFORE any
    # fallback runs. The fallback used to index ``labels[i]`` without
    # checking what a *different* panel already claimed, so
    # ``labels=["1", "2"]`` + panels ``[id="2", id=None]`` returned
    # ``["2", "2"]`` — two rows for the same (figure, panel). Reserving
    # first makes the result independent of panel order: a caption label
    # that any panel claims as its own ``panel_id`` is never handed out
    # as a fallback.
    explicit: list[str | None] = []
    taken: set[str] = set()
    for panel in panels:
        _pid = _compat._normalize_panel_label(panel.panel_id)
        if _pid and _compat.is_valid_panel_label(_pid):
            explicit.append(_pid)
            taken.add(_pid)
        else:
            explicit.append(None)

    def _first_unused_label(pool: list[str]) -> str | None:
        """First caption label that is valid and not used by any panel."""
        for raw in pool:
            if not isinstance(raw, str) or not raw:
                continue
            cand_lab = _compat._normalize_panel_label(raw) or raw
            if cand_lab and _compat.is_valid_panel_label(cand_lab) and cand_lab not in taken:
                return cand_lab
        return None

    out: list[str | None] = []
    for i, panel in enumerate(panels):
        pid = explicit[i]
        # Audit P1-4: the previous ``pid.isdigit() or len(pid) <= 3``
        # accepted OCR garbage like ``"P1"`` (multi-char alphanumeric)
        # or ``"ean"`` (multi-char alpha), polluting the pred set with
        # rows that drag pouille F1 down. Use ``is_valid_panel_label``
        # (which enforces ``^([A-H]|\d+[a-z]?)$``) so only digit,
        # digit+letter, or A-H markers pass through.
        if pid and _compat.is_valid_panel_label(pid):
            out.append(pid)
            continue
        # P1 2026-12-14: take the first caption label nobody has consumed
        # yet instead of ``labels[i]``. Index matching assumed panel order
        # == caption label order and silently re-used a label already
        # claimed by another panel. When the pool is exhausted (or every
        # remaining label is invalid) we fall through to OCR / None — we
        # never re-use a label.
        cand = _first_unused_label(labels)
        if cand is not None:
            taken.add(cand)
            out.append(cand)
            continue
        # Audit 2026-09-01 BL-27: the previous code only consulted
        # ``labels`` (caption-derived) when ``panel.panel_id`` was
        # invalid; if BOTH the panel_id and the caption label were
        # invalid, the loop emitted None — silently dropping the
        # real panel from the pred row set even though ``ocr_tokens``
        # may have a perfectly valid label token for the panel's
        # bbox. Add an OCR-token fallback: if any ``ocr_tokens`` entry
        # with a valid label shape lies inside the panel bbox, use
        # that. This recovers panels that the OCR pipeline correctly
        # identified but the caption parser mis-shaped.
        _panel_bbox = getattr(panel, "bbox", None)
        if _panel_bbox is not None and ocr_tokens:
            matched_cand: str | None = None
            for tok in ocr_tokens:
                ttext = (tok.text or "").strip()
                if not ttext:
                    continue
                cand = _compat._normalize_panel_label(ttext) or ttext
                if (
                    cand
                    and _compat.is_valid_panel_label(cand)
                    and cand not in taken
                    and _compat._token_in_panel(tok, panel)
                ):
                    matched_cand = cand
                    break
            if matched_cand is not None:
                taken.add(matched_cand)
                out.append(matched_cand)
                continue
        out.append(None)
    return out
