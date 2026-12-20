from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Audit 2026-09-07: deduplicate the IoU implementation — association.py
# has the identical function; import rather than maintain a copy.
from .association import _iou  # noqa: F401 — re-exported for self._iou call sites
from .preprocess import imread_unicode
from .types import PanelCandidate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Caption → expected panel-count parsing (research B / panel recall)
# ---------------------------------------------------------------------------
# The existing caption label extractors in ``association.py`` and
# ``grobid.py`` are tuned for mapping already-segmented panels to caption
# entries; run on a full caption they return label mentions rather than a
# panel count (e.g. ``"Fig. 5 (a-f)"`` yields ``['X']`` from a trailing
# ``"sample X."``; ``"(a,b,c)"`` yields nothing; ``"1-6"`` yields
# ``['6']``).  Expected-count parsing therefore uses explicit enumeration
# rules, reusing ``layout.CAPTION_LEAD_PATTERN`` to strip the leading
# figure header.
_MAX_EXPECTED_PANELS = 30
_PANEL_TOKEN_RE = re.compile(r"([A-Za-z]|\d{1,2})(?:-([A-Za-z]|\d{1,2}))?")
_DASH_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2043": "-",
    }
)
_PAREN_ENUM_RE = re.compile(r"\(([^()]{1,120})\)|\[([^\[\]]{1,120})\]")
_PAREN_SINGLE_LABEL_RE = re.compile(r"[\(\[]\s*([A-Za-z]|\d{1,2})\s*[\)\]]")
_KEYWORD_ENUM_RE = re.compile(
    r"\b(?:figures?|figs?|plates?|pls?)\.?\s*"
    r"(\d{1,2}(?!\d)(?:\s*-\s*\d{1,2}(?!\d))?"
    r"(?:\s*(?:[,;&]|\band\b)\s*\d{1,2}(?!\d)(?:\s*-\s*\d{1,2}(?!\d))?)*)",
    re.IGNORECASE,
)
_BARE_LEAD_ENUM_RE = re.compile(r"^\s*[.:;,]*\s*([A-Za-z0-9\s,;\-]+)")


def _canonical_panel_token(token: str) -> str:
    if token.isalpha():
        return token.lower()
    return str(int(token))


def _expand_panel_range(start: str, end: str) -> list[str] | None:
    if start.isalpha() and end.isalpha():
        s, e = start.lower(), end.lower()
        if not ("a" <= s <= "z" and "a" <= e <= "z") or s > e:
            return None
        return [chr(code) for code in range(ord(s), ord(e) + 1)]
    if start.isdigit() and end.isdigit():
        s, e = int(start), int(end)
        if s < 1 or e < s or e - s > 200:
            return None
        return [str(n) for n in range(s, e + 1)]
    return None


def _parse_panel_enumeration(spec: str) -> list[str] | None:
    """Expand a pure panel-label list like ``a-f``, ``a, b, c`` or ``1-6``.

    Returns de-duplicated labels in first-seen order, or ``None`` when the
    string contains anything other than single letters / 1-2 digit numbers,
    ranges and list separators. Mixed-kind ranges (``a-3``) are invalid.
    """
    spec = spec.strip()
    if not spec:
        return None
    collapsed = re.sub(r"\s*-\s*", "-", spec)
    parts = [p for p in re.split(r"[\s,;&]+", collapsed) if p]
    labels: list[str] = []
    seen: set[str] = set()
    saw_token = False
    for part in parts:
        if part.lower() == "and":
            continue
        m = _PANEL_TOKEN_RE.fullmatch(part)
        if not m:
            return None
        saw_token = True
        start, end = m.group(1), m.group(2)
        if end is None:
            expanded = [_canonical_panel_token(start)]
        else:
            expanded = _expand_panel_range(start, end)
            if expanded is None:
                return None
        for label in expanded:
            if label not in seen:
                seen.add(label)
                labels.append(label)
    if not saw_token or not labels:
        return None
    return labels


def _first_parenthesized_enumeration(text: str) -> list[str] | None:
    for m in _PAREN_ENUM_RE.finditer(text):
        content = (m.group(1) or m.group(2) or "").strip()
        if not content:
            continue
        labels = _parse_panel_enumeration(content)
        if labels and len(labels) >= 2:
            return labels
    return None


def _keyword_enumeration(text: str, limit: int = 300) -> list[str] | None:
    for m in _KEYWORD_ENUM_RE.finditer(text[:limit]):
        labels = _parse_panel_enumeration(m.group(1))
        if labels and len(labels) >= 2:
            return labels
    return None


def _bare_leading_enumeration(text: str) -> list[str] | None:
    m = _BARE_LEAD_ENUM_RE.match(text)
    if not m:
        return None
    spec = m.group(1).strip()
    # A bare sequence with no range / list delimiter ("1 2", "A B") is too
    # ambiguous to treat as a panel enumeration.
    if not re.search(r"[,;\-]", spec):
        return None
    labels = _parse_panel_enumeration(spec)
    if labels and len(labels) >= 2:
        return labels
    return None


def _repeated_parenthesized_labels(text: str) -> list[str] | None:
    labels: list[str] = []
    seen: set[str] = set()
    for m in _PAREN_SINGLE_LABEL_RE.finditer(text):
        label = _canonical_panel_token(m.group(1))
        if label not in seen:
            seen.add(label)
            labels.append(label)
    if len(labels) >= 2:
        return labels
    return None


def count_expected_panels_from_caption(caption: str) -> int | None:
    """Count the expected number of sub-panels declared by a figure caption.

    Supported forms (dash may be ASCII or Unicode en/em dash):
      - parenthesised / bracketed enumerations: ``(a-f)``, ``(a–f)``,
        ``(a,b,c)``, ``(1-6)``, ``(A–C, E)`` → expanded + de-duplicated;
      - plural figure/plate range lists: ``figs 1-6``, ``figures 1, 2, 3``,
        ``pl. 1, figs 1-6`` (only enumerations with >= 2 labels);
      - bare leading enumerations after the figure header: ``1-6`` or
        ``A-C`` (requires a range / list delimiter);
      - repeated single parenthesised labels: ``(a) ... (b) ... (c)``.

    Returns ``None`` when nothing can be parsed (single-token references
    such as ``(Fig. 9A)`` or plain ``Fig. 9A.`` are never treated as
    enumerations). The result is capped at ``_MAX_EXPECTED_PANELS`` (30).
    """
    if not caption or not isinstance(caption, str):
        return None
    normalized = caption.replace("\u00a0", " ")
    normalized = normalized.translate(_DASH_TRANSLATION)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        return None
    try:
        from .text_filters import looks_like_placeholder_caption

        if looks_like_placeholder_caption(normalized):
            return None
    except Exception:
        pass
    body = normalized
    try:
        from .layout import CAPTION_LEAD_PATTERN

        body = CAPTION_LEAD_PATTERN.sub("", body, count=1) or body
    except Exception:
        pass

    labels: list[str] | None = None
    labels = _first_parenthesized_enumeration(body)
    if labels is None:
        labels = _keyword_enumeration(body)
    if labels is None:
        labels = _bare_leading_enumeration(body)
    if labels is None:
        labels = _repeated_parenthesized_labels(body)
    if not labels:
        return None
    return min(len(labels), _MAX_EXPECTED_PANELS)


class PlateImageReadError(RuntimeError):
    """A plate / region image exists but cannot be decoded.

    2026-12-14 (P2): :meth:`PanelSegmenter.segment` used to ``return []``
    when ``imread_unicode`` came back ``None``. That happens for a missing
    file, a truncated ``page_NNN.png`` left behind by a crashed
    ``render_pdf_pages``, and a zero-byte file from a full disk — and an
    empty list is indistinguishable from "this page has no panels", so the
    plate was dropped silently while the run still reported success.
    Callers that genuinely want to skip unreadable pages must catch this
    explicitly.
    """


@dataclass(slots=True)
class SegmentationConfig:
    min_area: int = 2500
    score_threshold: float = 0.8
    use_sam2: bool = True
    grid_size: int = 6
    max_point_prompts: int = 48
    max_box_prompts: int = 24
    dedup_iou_threshold: float = 0.7
    # Reject connected components whose area is too large to be a
    # single specimen. On dense plates the morphological close in
    # ``_preprocess_enhanced`` merges the entire top half of the image
    # into one giant blob (Bandini 2011 plate 5: 975x507 covering 21
    # specimens). A real specimen is < ~20% of the image, so anything
    # bigger is a multi-specimen blob, not a single panel.
    max_single_panel_area_frac: float = 0.20
    # Reject very thin / wide strips. The enhanced path occasionally
    # returns the entire top row of a grid plate as a single 0.95 x
    # 0.05 strip; those aren't panels, they're "all the panels in
    # this row merged together".
    max_aspect_ratio: float = 4.0
    # Watershed splitting of multi-specimen CCs. After the Otsu /
    # enhanced branches produce their initial CCs, any CC whose
    # area exceeds ``min_area`` and whose area is "non-trivially
    # large" (e.g. >3x min_area) is passed through the watershed
    # splitter. A 3x3 dilate-based seed finder + distance transform
    # identifies local maxima as split seeds; cv2.watershed assigns
    # each non-boundary pixel to a seed. The result is multiple
    # sub-panels in place of the merged blob.
    use_watershed: bool = True
    # Lower bound for the *shape factor* of a CC before watershed
    # is invoked. CCs whose area is barely above ``min_area`` (i.e.
    # just a small isolated specimen, not a merged blob) are not
    # watershed candidates. Set to 3.0 = "if the CC is at least 3x
    # the min_area, try splitting it".
    watershed_area_multiple: float = 3.0
    # Minimum seed area for watershed split. Seeds smaller than
    # this are merged into their nearest neighbor (avoids 1-pixel
    # seeds that would over-segment).
    watershed_min_seed_area: int = 800
    # Expected-count supplementation (panel recall fix): when a caller
    # supplies ``expected_count`` and the initial segmentation finds fewer
    # panels, the largest panel is recursively split along a blank / low-ink
    # valley in its horizontal or vertical foreground projection. Children
    # shorter than ``projection_split_min_side`` (or below ``min_area``)
    # are rejected so the splitter cannot manufacture specks.
    projection_split_min_side: int = 40
    projection_split_min_gap: int = 8


class PanelSegmenter:
    def __init__(
        self,
        config: SegmentationConfig | None = None,
        checkpoint: str | None = None,
        model_cfg: str | None = None,
    ) -> None:
        self.config = config or SegmentationConfig()
        self.checkpoint = checkpoint
        self.model_cfg = model_cfg
        self._predictor = None
        self._sam2_init_failed = False
        self._lock = threading.Lock()
        # Diagnostics from the most recent ``segment`` / ``segment_image``
        # call. ``status`` is "unknown" when no ``expected_count`` was
        # supplied, otherwise "ok" | "under" | "over".
        self.last_diagnostics: dict[str, Any] = {
            "expected_count": None,
            "recalled_count": 0,
            "status": "unknown",
            "split_added": 0,
            "method": "",
        }

    def _lazy_init_sam2(self):
        if self._predictor is not None:
            return self._predictor
        if not self.config.use_sam2 or self._sam2_init_failed:
            return None
        with self._lock:
            if self._predictor is not None:
                return self._predictor
            try:
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor

                model = build_sam2(
                    self.model_cfg or "sam2_hiera_l.yaml",
                    self.checkpoint or "sam2_hiera_large.pt",
                    device="cuda",
                )
                self._predictor = SAM2ImagePredictor(model)
            except Exception as exc:
                import logging

                logging.getLogger(__name__).warning(
                    "SAM2 model failed to initialise (falling back to OpenCV): %s: %s",
                    type(exc).__name__,
                    exc,
                )
                self._predictor = None
                self._sam2_init_failed = True
        return self._predictor

    def segment(
        self, image_path: str | Path, expected_count: int | None = None
    ) -> list[PanelCandidate]:
        path = Path(image_path)
        image = imread_unicode(str(path))
        if image is None:
            reason = "undecodable image data"
            try:
                if not path.exists():
                    reason = "missing file"
                elif path.stat().st_size == 0:
                    reason = "zero-byte file (truncated render?)"
            except OSError:
                reason = "unreadable file"
            raise PlateImageReadError(f"cannot read plate image {path.name}: {reason}")
        if expected_count is None:
            return self.segment_image(image)
        return self.segment_image(image, expected_count=expected_count)

    def segment_image(
        self, image: np.ndarray, expected_count: int | None = None
    ) -> list[PanelCandidate]:
        predictor = self._lazy_init_sam2()
        if predictor is not None:
            panels = self._segment_with_sam2(image, predictor)
        else:
            panels = self._segment_with_opencv(image)
        return self._finalize_expected_count(image, panels, expected_count)

    def _finalize_expected_count(
        self,
        image: np.ndarray,
        panels: list[PanelCandidate],
        expected_count: int | None,
    ) -> list[PanelCandidate]:
        """Apply optional expected-count supplementation + record diagnostics.

        ``expected_count is None`` keeps the legacy behaviour (the exact
        panel list is returned unchanged; only ``last_diagnostics`` is
        updated with ``status="unknown"``). When supplied and the initial
        count is lower, the largest panels are recursively split along a
        projection-profile gap until the target is reached or no panel can
        be split. Over-counts are never merged (``status="over"``).
        """
        base_method = "opencv"
        for panel in panels:
            method = str((panel.metadata or {}).get("method", ""))
            if method.startswith("sam2"):
                base_method = "sam2"
                break
            if method.startswith("opencv"):
                base_method = "opencv"
        target: int | None = None
        if expected_count is not None:
            try:
                target = int(expected_count)
            except (TypeError, ValueError):
                target = None
            if target is not None and target <= 0:
                target = None
        if target is None:
            self.last_diagnostics = {
                "expected_count": None,
                "recalled_count": len(panels),
                "status": "unknown",
                "split_added": 0,
                "method": base_method,
            }
            return panels
        result = list(panels)
        split_added = 0
        if len(result) < target:
            result, split_added = self._supplement_panels_by_projection_split(image, result, target)
        final = len(result)
        if final == target:
            status = "ok"
        elif final < target:
            status = "under"
        else:
            status = "over"
        method = f"{base_method}+projection_gap_split" if split_added > 0 else base_method
        self.last_diagnostics = {
            "expected_count": target,
            "recalled_count": final,
            "status": status,
            "split_added": split_added,
            "method": method,
        }
        return result

    def _supplement_panels_by_projection_split(
        self,
        image: np.ndarray,
        panels: list[PanelCandidate],
        expected_count: int,
    ) -> tuple[list[PanelCandidate], int]:
        """Recursively split the largest panels until ``expected_count``.

        Returns ``(panels, split_added)`` where ``split_added`` is the net
        number of panels added over the input list. When the input list is
        empty the full image is used as a seed candidate, but only if a real
        split (>= 2 children) can be produced — otherwise the original empty
        result is preserved.
        """
        fg = self._preprocess_gray(image)
        img_area = int(image.shape[0] * image.shape[1])
        initial_count = len(panels)
        working = list(panels)
        seeded = False
        if not working and expected_count >= 2:
            h, w = image.shape[:2]
            working.append(
                PanelCandidate(
                    panel_id=None,
                    bbox=(0, 0, int(w), int(h)),
                    score=1.0,
                    metadata={"method": "projection_gap_split"},
                )
            )
            seeded = True
        failed: set[tuple[int, int, int, int]] = set()
        while len(working) < expected_count:
            order = sorted(
                range(len(working)),
                key=lambda i: working[i].bbox[2] * working[i].bbox[3],
                reverse=True,
            )
            split_done = False
            for idx in order:
                candidate = working[idx]
                if candidate.bbox in failed:
                    continue
                children = self._split_panel_by_projection(fg, candidate, img_area)
                if children:
                    working[idx : idx + 1] = children
                    split_done = True
                    break
                failed.add(candidate.bbox)
            if not split_done:
                break
        if seeded and len(working) < 2:
            return [], 0
        working.sort(key=lambda c: (c.bbox[1], c.bbox[0]))
        added = max(0, len(working) - initial_count)
        return working, added

    def _projection_gaps(self, profile: np.ndarray) -> list[tuple[int, int]]:
        """Return ``(start, end)`` runs of low-ink profile positions."""
        n = int(profile.shape[0])
        if n <= 0:
            return []
        max_val = float(profile.max())
        if max_val <= 0:
            return []
        threshold = max(0.01, 0.10 * max_val)
        active = profile > threshold
        if not bool(active.any()):
            return []
        first = int(np.argmax(active))
        last = n - 1 - int(np.argmax(active[::-1]))
        min_gap = max(int(self.config.projection_split_min_gap), int(0.01 * n))
        gaps: list[tuple[int, int]] = []
        i = first + 1
        while i < last:
            if not active[i]:
                j = i
                while j < last and not active[j]:
                    j += 1
                if j - i >= min_gap:
                    gaps.append((i, j))
                i = j
            else:
                i += 1
        return gaps

    def _split_panel_by_projection(
        self,
        fg: np.ndarray,
        panel: PanelCandidate,
        img_area: int,
    ) -> list[PanelCandidate]:
        """Split one panel into two along its widest blank projection valley."""
        x, y, w, h = (int(v) for v in panel.bbox)
        if w <= 1 or h <= 1:
            return []
        img_h, img_w = fg.shape[:2]
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(img_w, x + w)
        y1 = min(img_h, y + h)
        if x1 - x0 <= 1 or y1 - y0 <= 1:
            return []
        crop = fg[y0:y1, x0:x1]
        if not bool(np.any(crop)):
            return []
        candidates: list[tuple[int, str, int]] = []
        col_profile = (crop > 0).mean(axis=0)
        row_profile = (crop > 0).mean(axis=1)
        for axis, profile in (("x", col_profile), ("y", row_profile)):
            for gap_start, gap_end in self._projection_gaps(profile):
                gap_width = int(gap_end - gap_start)
                candidates.append((gap_width, axis, int((gap_start + gap_end) // 2)))
        candidates.sort(key=lambda item: (-item[0], 0 if item[1] == "x" else 1, item[2]))
        for _gap_width, axis, cut in candidates:
            children = self._build_projection_children(crop, panel, x0, y0, axis, cut, img_area)
            if children:
                return children
        return []

    def _build_projection_children(
        self,
        crop: np.ndarray,
        panel: PanelCandidate,
        x0: int,
        y0: int,
        axis: str,
        cut: int,
        img_area: int,
    ) -> list[PanelCandidate]:
        if cut <= 0:
            return []
        if axis == "x":
            if cut >= crop.shape[1]:
                return []
            regions = [(crop[:, :cut], 0, 0), (crop[:, cut:], cut, 0)]
        else:
            if cut >= crop.shape[0]:
                return []
            regions = [(crop[:cut, :], 0, 0), (crop[cut:, :], 0, cut)]
        children: list[PanelCandidate] = []
        for region, offset_x, offset_y in regions:
            if region.size == 0 or not bool(np.any(region)):
                return []
            cols = np.flatnonzero(region.any(axis=0))
            rows = np.flatnonzero(region.any(axis=1))
            if cols.size == 0 or rows.size == 0:
                return []
            rx0, rx1 = int(cols[0]), int(cols[-1]) + 1
            ry0, ry1 = int(rows[0]), int(rows[-1]) + 1
            bw, bh = rx1 - rx0, ry1 - ry0
            if bw <= 0 or bh <= 0:
                return []
            if min(bw, bh) < self.config.projection_split_min_side:
                return []
            area = bw * bh
            if area < self.config.min_area:
                return []
            aspect = max(bw, bh) / max(1, min(bw, bh))
            if aspect > self.config.max_aspect_ratio:
                return []
            bx = x0 + offset_x + rx0
            by = y0 + offset_y + ry0
            source_method = (panel.metadata or {}).get("method")
            metadata: dict[str, Any] = dict(panel.metadata or {})
            metadata["method"] = "projection_gap_split"
            metadata["split_axis"] = "vertical" if axis == "x" else "horizontal"
            if source_method and source_method != "projection_gap_split":
                metadata["source_method"] = source_method
            children.append(
                PanelCandidate(
                    panel_id=None,
                    bbox=(int(bx), int(by), int(bw), int(bh)),
                    score=min(1.0, float(area) / float(img_area)) if img_area > 0 else 0.0,
                    metadata=metadata,
                )
            )
        return children if len(children) == 2 else []

    def unload_sam2(self) -> None:
        """Drop the SAM2 predictor reference and release CUDA memory.

        Audit 2026-08-02 (N5): on the web server each job constructs a
        fresh ``RadiolarianPipeline`` → fresh ``PanelSegmenter`` → fresh
        SAM2 predictor (~900 MB on the GPU). When the job finishes the
        pipeline object goes out of scope and Python's refcount drops
        the predictor — but PyTorch's CUDA caching allocator does NOT
        release the cached blocks back to the driver until
        ``torch.cuda.empty_cache()`` is called (and even then only
        optionally). With sequential uploads the GPU footprint grew
        linearly until OOM on the 5th-6th job.

        Behaviour:
        - Drops ``self._predictor`` (the SAM2ImagePredictor wrapper
          plus the underlying model).
        - Calls ``torch.cuda.empty_cache()`` if torch is importable.
        - Safe to call when SAM2 was never initialised (no-op).
        - Clears any prior init-failure marker so a later call can retry.
        - Thread-safe via ``self._lock`` (predictor was created under it).
        """
        with self._lock:
            # A previous failed init must not permanently disable SAM2.
            self._sam2_init_failed = False
            if self._predictor is None:
                return
            # Drop the reference first so any subsequent
            # ``_lazy_init_sam2`` rebuilds from scratch.
            self._predictor = None
        try:
            import torch  # local import — torch is optional at runtime

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            # torch missing or CUDA unavailable — nothing to free.
            pass

    def _preprocess_gray(self, image: np.ndarray) -> np.ndarray:
        """Shared grayscale+blur+threshold preprocessing.

        Two paths are produced and the caller picks the better one:
          - ``th_otsu``   : plain Otsu (fast; works for sparse plates like pl01)
          - ``th_enhanced``: morphological open→close→erode + adaptive threshold
                             (handles dense plates like pl04 where specimens
                             touch, scale bars merge into the blob, and the
                             background has SEM metadata text strips)
        ``_segment_with_opencv`` runs both and merges the results so that
        dense plates aren't silently under-segmented.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, th_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.count_nonzero(th_otsu) > th_otsu.size // 2:
            th_otsu = cv2.bitwise_not(th_otsu)
        return th_otsu

    @staticmethod
    def _preprocess_enhanced(gray: np.ndarray) -> np.ndarray:
        """Morphological pipeline for dense plates with touching specimens.

        Steps (LLM-suggested):
          1. Morphological OPEN with 5x5 rect → removes scale bars / labels
          2. Morphological CLOSE with 7x7 ellipse → fills lattice pores
             (reduced from 9x9: the larger kernel merged entire rows of
             hollis2006 pl03 into single CCs, dropping 3 panels per plate)
          3. 3x3 erode → breaks spine-to-spine bridges between specimens
          4. Adaptive Gaussian threshold (block=51, C=5) → handles the
             non-uniform background that defeats global Otsu
        """
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        img_open = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_open)
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        img_closed = cv2.morphologyEx(img_open, cv2.MORPH_CLOSE, kernel_close)
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        img_eroded = cv2.erode(img_closed, kernel_erode, iterations=1)
        binary = cv2.adaptiveThreshold(
            img_eroded,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            51,
            5,
        )
        return binary

    @staticmethod
    def _watershed_split_cc(
        gray: np.ndarray,
        binary: np.ndarray,
        cc_bbox: tuple[int, int, int, int],
        min_seed_area: int,
    ) -> list[tuple[int, int, int, int]]:
        """Split a single connected component via the watershed algorithm.

        Phase A.2 implementation: when the Otsu/enhanced branches return
        a CC that is large enough to be a merged-blob candidate (e.g. 2
        touching specimens that the morphology didn't break apart), the
        watershed algorithm can split it into sub-regions.

        Algorithm (4 steps, all standard watershed):
          1. Crop the binary mask to the CC's bounding box and zero the
             background.
          2. Compute the distance transform of the (cropped) binary
             mask. Local maxima of the distance transform are the
             "centers" of the constituent specimens.
          3. Find the seeds: dilate the distance transform with a 3x3
             kernel so neighbouring maxima collapse to a single point,
             threshold at 0.7 * max, then run connected components.
             Each CC of the thresholded map is a seed.
          4. Apply cv2.watershed with the seed markers (label 1 = first
             seed, label 2 = second seed, etc.). The watershed
             boundaries are marked with -1; positive labels are the
             sub-regions. The label-0 background (i.e. the area outside
             the original CC) is masked out before returning bboxes.

        Returns a list of (x, y, w, h) bboxes in the **original image's
        coordinate system** (not the cropped one — the caller wants
        global coordinates).
        """
        x0, y0, w, h = cc_bbox
        # Crop the binary mask to the CC's bounding box.
        crop_bin = binary[y0 : y0 + h, x0 : x0 + w]
        if crop_bin.size == 0 or not np.any(crop_bin):
            return []
        # A caller's bbox can include neighbouring background components.
        # Watershed must only grow through the target (largest) CC; otherwise
        # a small nearby speck is treated as unknown foreground and assigned
        # to the nearest specimen seed.
        n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(crop_bin, connectivity=8)
        if n_cc <= 1:
            return []
        largest_label = 1 + int(np.argmax(cc_stats[1:, cv2.CC_STAT_AREA]))
        crop_bin = np.where(cc_labels == largest_label, crop_bin, 0).astype(np.uint8)
        # Crop the grayscale image too — cv2.watershed needs a 3-channel
        # 8-bit image (the standard recipe is to convert grayscale to BGR).
        crop_gray = gray[y0 : y0 + h, x0 : x0 + w]
        if crop_gray.ndim == 2:
            crop_bgr = cv2.cvtColor(crop_gray, cv2.COLOR_GRAY2BGR)
        else:
            crop_bgr = crop_gray

        # Distance transform. The "DIST_L2" mask gives Euclidean
        # distance to the nearest zero pixel; we use the binary CC
        # as the foreground mask.
        dist = cv2.distanceTransform(crop_bin, cv2.DIST_L2, 5)
        # Local-maxima detection. We use a "ridge-extraction"
        # approach: threshold the distance transform at 70% of its
        # max value to get the "high-ridge" region, then connected
        # components that ridge region to find seeds. A single
        # dist==dilate(dist) local-max test only gives 1-pixel peaks
        # because the dist values are smoothly varying; ridge
        # extraction gives a region of ~10-30 pixels per seed.
        dmax = float(dist.max())
        if dmax <= 0:
            return []
        ridge_mask = (dist > 0.7 * dmax).astype(np.uint8) * 255
        n_ridges, ridge_labels, ridge_stats, _ = cv2.connectedComponentsWithStats(
            ridge_mask,
            connectivity=8,
        )
        if n_ridges <= 1:
            return []  # no real split possible (only 1 ridge = same as 1 blob)
        # Use each ridge CC as a seed. Place the seed marker value
        # (ridge_idx + 1) at the ridge's pixels. CV2.watershed
        # convention:
        #   marker == 0  → unknown (watershed will assign to nearest seed)
        #   marker == 1  → seed 1
        #   marker == 2  → seed 2 (each unique positive value is one seed)
        # The watershed then EXPANDS each seed into the surrounding
        # unknown (marker == 0) region, drawing boundaries (marker == -1)
        # where two seeds meet.
        n_seeds = n_ridges
        seed_labels = ridge_labels
        seed_stats = ridge_stats
        peak_mask = ridge_mask > 0
        # Build a markers image: 0 for unknown (watershed to decide),
        # unique positive value per seed. Background pixels (crop_bin
        # == 0) and unknown foreground (not yet covered by a seed)
        # both start at 0.
        markers = np.zeros(crop_bin.shape, dtype=np.int32)
        # Watershed treats marker 0 as unknown and would grow the nearest
        # seed into background pixels. Pin all out-of-component pixels to
        # the watershed boundary label before inference.
        markers[crop_bin == 0] = -1
        # P1-4 fix: use a separate marker counter so that skipping small
        # seeds (continue) does NOT create gaps in marker values.
        # Previously seed_idx+1 drifted from seed_stats[seed_idx] when
        # seeds were skipped, causing wrong boundary assignments in
        # cv2.watershed and missing sub-regions in the post-watershed loop.
        marker_val = 1
        for seed_idx in range(1, n_seeds):
            sx, sy, sw, sh, sa = seed_stats[seed_idx]
            if sa < min_seed_area:
                # Tiny seed: skip — the watershed boundary will eat
                # most of it and we'll over-segment.
                continue
            marker_val += 1
            # Place this seed's marker value at the ridge's pixels.
            markers[seed_labels == seed_idx] = marker_val
        # Apply watershed.
        cv2.watershed(crop_bgr, markers)
        # Collect sub-region bboxes from the post-watershed labels.
        sub_bboxes: list[tuple[int, int, int, int]] = []
        # P1-4 fix: max label is marker_val (not n_seeds), because skipped
        # seeds leave gaps and the watershed output only contains marker_val
        # labels that were actually placed.
        for label in range(2, marker_val + 1):
            sub_mask = markers == label
            if not sub_mask.any():
                continue
            ys, xs = np.where(sub_mask)
            if len(xs) == 0:
                continue
            sx0, sx1 = int(xs.min()), int(xs.max() + 1)
            sy0, sy1 = int(ys.min()), int(ys.max() + 1)
            sub_bboxes.append((sx0 + x0, sy0 + y0, sx1 - sx0, sy1 - sy0))
        return sub_bboxes

    def _segment_with_sam2(self, image: np.ndarray, predictor) -> list[PanelCandidate]:
        # Audit 2026-09-01 (systemic #1 — the highest-impact BLOCKER):
        # SAM2ImagePredictor is **single-image stateful**. ``set_image(rgb)``
        # populates an internal feature cache that ``predict`` reads from.
        # Multiple workers sharing one ``PanelSegmenter`` (``run()`` uses
        # ``ThreadPoolExecutor(num_workers)``) would otherwise race: one
        # worker calls ``set_image`` while another worker is mid-``predict``
        # → the second worker reads the first worker's features and returns
        # a bbox drawn against the wrong image. There is **no exception**;
        # the only symptom is silently-wrong ``PanelCandidate`` bboxes that
        # ``match_panels`` then uses as ground truth. Historically this is
        # the prime suspect behind the 24 % image-verified F1 ceiling on
        # 9-paper eval.
        #
        # Lock the **inference** too, not just lazy-init. Init lock is
        # released before this function is entered, so a fresh acquisition
        # here does not nest. Inference overhead is dominated by GPU, so
        # the lock contention is negligible.
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        try:
            with self._lock:
                predictor.set_image(rgb)
                point_prompts, box_prompts = self._generate_sam2_prompts(image)
                candidates: list[PanelCandidate] = []

                # 1) 点提示：更适合细碎目标。
                for x, y in point_prompts[: self.config.max_point_prompts]:
                    masks, scores, _ = predictor.predict(
                        point_coords=np.array([[x, y]], dtype=np.float32),
                        point_labels=np.array([1], dtype=np.int32),
                        multimask_output=True,
                    )
                    candidates.extend(self._masks_to_candidates(masks, scores, method="sam2-point"))

                # 2) 框提示：提升对整块panel区域的召回。
                for box in box_prompts[: self.config.max_box_prompts]:
                    masks, scores, _ = predictor.predict(
                        box=np.array(box, dtype=np.float32),
                        multimask_output=True,
                    )
                    candidates.extend(self._masks_to_candidates(masks, scores, method="sam2-box"))

                candidates = self._deduplicate_candidates(candidates)
            candidates.sort(key=lambda c: (c.bbox[1], c.bbox[0]))
            return candidates or self._segment_with_opencv(image)
        except Exception as exc:
            logger.warning("SAM2 inference failed; falling back to OpenCV: %s", exc)
            return self._segment_with_opencv(image)

    def _masks_to_candidates(
        self, masks: np.ndarray, scores: np.ndarray, method: str
    ) -> list[PanelCandidate]:
        out: list[PanelCandidate] = []
        for mask, score in zip(masks, scores):
            score_f = float(score)
            if score_f < self.config.score_threshold:
                continue
            ys, xs = np.where(mask)
            if len(xs) == 0 or len(ys) == 0:
                continue
            x0, y0 = int(xs.min()), int(ys.min())
            x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
            w, h = x1 - x0, y1 - y0
            if w * h < self.config.min_area:
                continue
            out.append(
                PanelCandidate(
                    panel_id=None,
                    bbox=(x0, y0, w, h),
                    score=score_f,
                    metadata={"method": method},
                )
            )
        return out

    def _generate_sam2_prompts(
        self, image: np.ndarray
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float, float, float]]]:
        h, w = image.shape[:2]

        # A. 连通域中心点与外接框（针对密集碎片的高召回提示）
        th = self._preprocess_gray(image)
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(th, connectivity=8)

        point_prompts: list[tuple[float, float]] = []
        box_prompts: list[tuple[float, float, float, float]] = []
        img_area = h * w
        for i in range(1, num_labels):
            x, y, bw, bh, area = stats[i]
            # Prompts are hypotheses for SAM2, not final panel accepts. Keep
            # small components eligible so compact specimens are not lost
            # before the model can refine them.
            if area < max(1, int(self.config.min_area * 0.1)):
                continue
            if area > img_area * 0.95:
                continue
            cx, cy = centroids[i]
            point_prompts.append((float(cx), float(cy)))
            # SAM2 expects an inclusive xyxy box; OpenCV stats store
            # width/height, so the far edge is x + bw (and y + bh).
            box_prompts.append((float(x), float(y), float(x + bw + 1), float(y + bh + 1)))

        # B. 自适应网格点（弥补连通域漏检）
        g = max(2, int(self.config.grid_size))
        for gy in range(1, g + 1):
            for gx in range(1, g + 1):
                px = w * gx / (g + 1)
                py = h * gy / (g + 1)
                point_prompts.append((float(px), float(py)))

        # 去重
        point_prompts = self._dedup_points(point_prompts)
        box_prompts = self._dedup_boxes(box_prompts)
        return point_prompts, box_prompts

    def _deduplicate_candidates(self, candidates: list[PanelCandidate]) -> list[PanelCandidate]:
        if not candidates:
            return []
        kept: list[PanelCandidate] = []
        for c in sorted(candidates, key=lambda x: x.score, reverse=True):
            if any(self._iou(c.bbox, k.bbox) >= self.config.dedup_iou_threshold for k in kept):
                continue
            kept.append(c)
        return kept

    # Audit 2026-09-07: delegate to association._iou (dedup).
    _iou = staticmethod(_iou)

    @staticmethod
    def _dedup_points(
        points: list[tuple[float, float]], eps: float = 8.0
    ) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for p in points:
            if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > eps * eps for q in out):
                out.append(p)
        return out

    @staticmethod
    def _dedup_boxes(
        boxes: list[tuple[float, float, float, float]],
    ) -> list[tuple[float, float, float, float]]:
        out: list[tuple[float, float, float, float]] = []
        seen = set()
        for b in boxes:
            key = tuple(int(v // 4) for v in b)
            if key in seen:
                continue
            seen.add(key)
            out.append(b)
        return out

    def _segment_with_opencv(self, image: np.ndarray) -> list[PanelCandidate]:
        """OpenCV panel segmentation. Uses Otsu as the baseline and the
        LLM-suggested morphology+adaptive path as a *supplement* (not a
        duplicate). Anything the enhanced path finds that the Otsu path
        missed is added, provided it doesn't overlap an Otsu panel
        (IoU < 0.1) — otherwise we'd double-count the same specimen.

        The enhanced path is the fix for plates where:
          - specimens touch (e.g. Plate 4 of Feng 2007)
          - scale bars / labels merge with the specimen blob
          - SEM metadata strips overlay the bottom row

        Phase A.2: watershed post-processing. Any "large" CC (area
        >= 3x min_area) that survives the area/aspect filters is
        passed through ``_watershed_split_cc`` and replaced by its
        sub-regions. The threshold of "3x min_area" is below the
        ``max_single_panel_area_frac`` (0.20) so this fires on
        moderate-size merged blobs, not just the giant ones the
        area filter already rejects.
        """
        thresh_otsu = self._preprocess_gray(image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        thresh_enh = self._preprocess_enhanced(gray)

        img_area = image.shape[0] * image.shape[1]

        def _ccs(thresh: np.ndarray, source: str) -> list[PanelCandidate]:
            out: list[PanelCandidate] = []
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
            for i in range(1, num_labels):
                x, y, w, h, area = stats[i]
                if area < self.config.min_area:
                    continue
                if area > img_area * 0.95:
                    continue
                if w * h > img_area * 0.9:
                    continue
                # Reject CCs that are clearly multi-specimen blobs (the
                # enhanced path's morphological close frequently merges
                # the top half of a dense plate into one giant CC).
                if area > img_area * self.config.max_single_panel_area_frac:
                    continue
                if w * h > 0 and max(w, h) > 0:
                    aspect = max(w, h) / max(1, min(w, h))
                    if aspect > self.config.max_aspect_ratio:
                        continue
                # Reject tiny fragments: radiolarian specimens in this corpus
                # are typically 80+ pixels on the short side. CCs smaller than
                # that on either axis are almost always text/labels, scale
                # bars, or partial-specimen noise (Plate 4 of Feng 2007
                # otherwise produces 10-15 such fragments from the enhanced
                # path). 80px is well below the smallest real specimen in
                # the test corpus (pl01 minimum short side is 175 px).
                if min(w, h) < 80:
                    continue
                out.append(
                    PanelCandidate(
                        panel_id=None,
                        bbox=(int(x), int(y), int(w), int(h)),
                        score=min(1.0, area / img_area),
                        metadata={"method": source},
                    )
                )
            return out

        otsu_panels = _ccs(thresh_otsu, "opencv-otsu")
        enh_panels = _ccs(thresh_enh, "opencv-enhanced")

        # Keep all Otsu panels (baseline) + only the enhanced panels that
        # don't overlap any Otsu panel (i.e. genuinely new specimens).
        accepted = list(otsu_panels)
        for ep in enh_panels:
            if all(self._iou(ep.bbox, op.bbox) < 0.1 for op in otsu_panels):
                accepted.append(ep)

        # Phase A.2: watershed split on "large" CCs. For each accepted
        # panel whose area is >= watershed_area_multiple * min_area, run
        # the watershed splitter. If it returns >=2 sub-regions, replace
        # the original panel with the sub-regions. The original is
        # always removed (a CC that we believe to be a merged blob is
        # almost certainly not a single specimen). The sub-regions are
        # re-filtered through the same area / aspect / min-short-side
        # checks as the initial CC pass, so a watershed that "splits"
        # a CC into two half-sized blobs that are still too large will
        # discard both halves (better to over-reject than to keep a
        # merged blob labeled as a panel).
        if self.config.use_watershed:
            new_accepted: list[PanelCandidate] = []
            for c in accepted:
                x, y, w, h = c.bbox
                area = w * h
                if area < self.config.min_area * self.config.watershed_area_multiple:
                    new_accepted.append(c)
                    continue
                # Run watershed on the binary threshold that originally
                # produced this panel. Fall back to the Otsu binary if
                # the source is the enhanced path (which is harder to
                # invert; the Otsu binary contains a superset of the
                # foreground pixels anyway).
                if c.metadata.get("method") == "opencv-otsu":
                    src_bin = thresh_otsu
                else:
                    src_bin = thresh_enh
                sub_bboxes = self._watershed_split_cc(
                    gray,
                    src_bin,
                    (int(x), int(y), int(w), int(h)),
                    self.config.watershed_min_seed_area,
                )
                if len(sub_bboxes) < 2:
                    # Watershed found 0 or 1 sub-regions — not a real
                    # split, keep the original panel as-is.
                    new_accepted.append(c)
                    continue
                # Replace the original panel with the sub-regions,
                # re-applying the area / aspect / min-short-side
                # filters. A "split" that produces two half-bigs is
                # better discarded than kept.
                sub_added = 0
                for sb in sub_bboxes:
                    sx, sy, sw, sh = sb
                    sa = sw * sh
                    if sa < self.config.min_area:
                        continue
                    if sa > img_area * self.config.max_single_panel_area_frac:
                        continue
                    if sw * sh > img_area * 0.9:
                        continue
                    aspect = max(sw, sh) / max(1, min(sw, sh))
                    if aspect > self.config.max_aspect_ratio:
                        continue
                    if min(sw, sh) < 80:
                        continue
                    new_accepted.append(
                        PanelCandidate(
                            panel_id=None,
                            bbox=(int(sx), int(sy), int(sw), int(sh)),
                            score=min(1.0, sa / img_area),
                            metadata={"method": c.metadata.get("method", "opencv") + "+watershed"},
                        )
                    )
                    sub_added += 1
                if sub_added == 0:
                    # All watershed sub-regions were rejected by the
                    # post-filter; keep the original (which is
                    # probably a noisy single specimen, not a merged
                    # blob).
                    new_accepted.append(c)
            accepted = new_accepted

        accepted.sort(key=lambda c: (c.bbox[1], c.bbox[0]))

        # Audit 2026-08-02 (Fix 2): if standard pass returns <=1 panel
        # and image is large, try tiling. This recovers dense-plate
        # panels (e.g. Bandini 2011 pl07 has 23 specimens in one plate).
        h, w = image.shape[:2]
        if len(accepted) <= 1 and h >= 600 and w >= 600:
            try:
                tiled = self._tile_and_segment(image, grid=(2, 2))
                if len(tiled) > len(accepted):
                    accepted = tiled
            except Exception as exc:
                import logging

                logging.getLogger(__name__).debug(
                    "tile-and-segment fallback failed: %s",
                    exc,
                )

        return accepted

    def _tile_and_segment(
        self,
        image: np.ndarray,
        grid: tuple[int, int] = (2, 2),
        overlap: int = 20,
    ) -> list[PanelCandidate]:
        """Fallback: tile the image into a grid and run CC on each tile.

        For dense plates where morphological close fuses many specimens into
        one giant CC rejected by ``max_single_panel_area_frac``, this fallback
        splits the plate into sub-tiles, runs OpenCV CC on each, and merges
        results with offsets applied back to original-frame coordinates.

        Audit 2026-08-02 (Fix 2): Bandini 2011 pl07 has 23 specimens in one
        plate image; the standard CC pass fuses them all into one giant blob
        that's > 0.20 of plate area -> 0 panels -> only 1 fullpage fallback row.
        Tiling recovers 20+ panels in the audit's E2E data.
        """
        h, w = image.shape[:2]
        rows, cols = grid
        th_h = h // rows
        th_w = w // cols
        out: list[PanelCandidate] = []
        for r in range(rows):
            for c in range(cols):
                y0 = max(0, r * th_h - overlap)
                x0 = max(0, c * th_w - overlap)
                y1 = min(h, (r + 1) * th_h + overlap) if r < rows - 1 else h
                x1 = min(w, (c + 1) * th_w + overlap) if c < cols - 1 else w
                tile = image[y0:y1, x0:x1].copy()
                tile_panels = self._segment_with_opencv(tile)
                for p in tile_panels:
                    bx, by, bw, bh = p.bbox
                    # Convert tile-frame bbox back to original-frame
                    out.append(
                        PanelCandidate(
                            panel_id=p.panel_id,
                            bbox=(int(bx + x0), int(by + y0), int(bw), int(bh)),
                            score=p.score,
                            metadata={
                                **(p.metadata or {}),
                                "method": (p.metadata or {}).get("method", "opencv") + "+tiled",
                            },
                        )
                    )
        return out
