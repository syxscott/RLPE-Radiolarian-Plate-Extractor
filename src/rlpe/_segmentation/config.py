"""Segmentation configuration and image-read error types."""

from __future__ import annotations

from dataclasses import dataclass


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
    sam2_device: str = "auto"

    def __post_init__(self) -> None:
        if self.sam2_device not in {"auto", "cpu", "cuda"}:
            raise ValueError("sam2_device must be auto, cpu, or cuda")
