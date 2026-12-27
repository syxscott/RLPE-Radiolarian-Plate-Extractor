from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _compat


class DetectionRecoveryMixin:
    if TYPE_CHECKING:
        _ocr_printed_panel_assignments: Any
        config: Any
        segmenter: Any

    def _recover_bboxes_via_segmentation(
        self,
        results: list[dict[str, Any]],
        region_img: np.ndarray | None,
        paper_id: str,
        figure_id: str,
        llm_panels: list[Any] | None = None,
        allow_rank_fallback: bool = True,
        pre_segmented: list[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Phase 67: recover real per-panel bboxes when all rows for a
        figure share a placeholder bbox.

        Background: LLM-first extraction returns rows whose ``bbox=None``
        and ``panel_path=None``. The classical crop writer at :5108-5145
        is only reachable on the fallback path, so LLM-first rows go out
        with no bbox and the image-verified eval collapses (8.3% on v18
        because EasyOCR reads the topmost-leftmost printed label on the
        WHOLE plate image instead of the named panel).

        This helper is a **no-op when any row already has a real
        subregion bbox** (the common case for non-OD figures and any
        figure where Stage 3 / YOLO / classical CV produced real
        bboxes). It only fires when **every** row for this figure has a
        placeholder bbox (``None`` / ``(0, 0, 0, 0)`` /
        ``(0, 0, W, H)``).

        On fire: run ``self.segmenter._segment_with_opencv(region_img)``
        to get real subregion bboxes, pair them with the LLM rows by
        reading order (numeric panel_id ascending), stamp each row's
        bbox and write the per-panel crop to
        ``panels/<paper_id>/<figure_id>/panel_NN.png``.
        """
        if not results or region_img is None:
            return results

        h_img, w_img = region_img.shape[:2]
        full_image_bbox = [0, 0, int(w_img), int(h_img)]

        def _is_placeholder(bbox: Any) -> bool:
            if bbox is None:
                return True
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                return True
            bx = list(bbox)
            # (0, 0, 0, 0) degenerate placeholder.
            if bx == [0, 0, 0, 0]:
                return True
            # (0, 0, W, H) whole-image placeholder.
            if bx == [0, 0, int(w_img), int(h_img)]:
                return True
            return False

        # If ANY row already has a real subregion bbox, someone else
        # already recovered bboxes for this figure; do nothing.
        for r in results:
            if not _is_placeholder(r.get("bbox")):
                return results

        # All placeholder — run segmentation unless the caller already
        # produced it for the pre-reconciliation OCR evidence pass.
        if pre_segmented is not None:
            segmented = pre_segmented
        elif llm_panels:
            # Stage 3 already returned labelled boxes; there is nothing
            # to gain from an OpenCV pass whose merged boxes caused the
            # panel-number mis-mapping this path exists to avoid.
            segmented = []
        else:
            try:
                segmented = self.segmenter._segment_with_opencv(region_img)
            except Exception as exc:  # pragma: no cover - defensive
                _compat.logger.warning(
                    "Phase 67 bbox recovery: segmentation failed for %s/%s: %s",
                    paper_id,
                    figure_id,
                    exc,
                )
                return results

        if not segmented and not llm_panels:
            _compat.logger.debug(
                "Phase 67 bbox recovery: segmentation returned 0 panels for %s/%s",
                paper_id,
                figure_id,
            )
            return results

        segmented = list(segmented)
        llm_seg_by_label: dict[str, int] = {}
        for panel in llm_panels or []:
            raw_label = getattr(panel, "visible_label", None) or getattr(panel, "panel_id", None)
            label = _compat._normalize_panel_label(str(raw_label or ""))
            if not label or label in llm_seg_by_label:
                continue
            bbox = tuple(int(v) for v in panel.bbox)
            llm_seg_by_label[label] = len(segmented)
            segmented.append(
                _compat.PanelCandidate(
                    panel_id=label,
                    bbox=bbox,
                    score=float(getattr(panel, "confidence", 0.8) or 0.8),
                    metadata={"method": "llm_stage3", "visible_label": label},
                )
            )

        # Sort LLM rows by numeric panel_id (1, 2, 3, …). Fall back to
        # string sort for non-numeric ids (e.g. "1a", "10b").
        def _panel_sort_key(r: dict[str, Any]) -> tuple[int, int, str]:
            pid = r.get("panel_id")
            try:
                return (0, int(str(pid).strip()), "")
            except (ValueError, TypeError):
                return (1, 0, str(pid) if pid is not None else "")

        sorted_results = sorted(results, key=_panel_sort_key)

        # Audit 2026-09-03 (BLOCKER-#4): when N_panels != N_segs the
        # historical ``for idx in range(min(...))`` index pairing
        # produced a sub-optimal assignment — e.g. 7 LLM rows but 9
        # segmentation CCs meant rows 6-7 were paired with the
        # bottom-most two CCs even if the bottom-most CC was actually
        # extra noise. Switch to Hungarian assignment (scipy) with
        # reading-order rank distance as the cost (the only signal
        # available when all rows are placeholder bboxes, which is
        # the Phase 67 entry condition). If a row carries a 2D
        # position hint in its metadata (``expected_centroid_x`` /
        # ``expected_centroid_y`` or ``bbox`` that we already
        # rejected as a placeholder because the LLM provided a
        # separate 2D hint), IoU against the seg is layered on top.
        # Falls back to reading-order index pairing if scipy is
        # unavailable so the test suite and air-gapped installs
        # still work.
        n_panels = len(sorted_results)
        n_segs = len(segmented)
        # 2026-12-14 (pipeline_a P2-5): this used to open with
        # ``if n_panels < len(sorted_results) or n_segs < len(segmented): pass``.
        # Both operands were just assigned from those same ``len()`` calls, so
        # the comparison was ALWAYS False and the branch could never run — while
        # the real length handling lives in the warning below. Removed rather
        # than kept as a "defensive" no-op that hides the missing pre-check.
        if n_panels > n_segs:
            _compat.logger.warning(
                "Phase 67 bbox recovery: %s/%s LLM declared %d panels but "
                "segmentation found only %d; %d rows will keep placeholder "
                "bbox",
                paper_id,
                figure_id,
                n_panels,
                n_segs,
                n_panels - n_segs,
            )
        elif n_segs > n_panels:
            _compat.logger.debug(
                "Phase 67 bbox recovery: %s/%s segmentation found %d CCs but "
                "LLM declared only %d panels; %d CCs unpaired (likely "
                "background noise)",
                paper_id,
                figure_id,
                n_segs,
                n_panels,
                n_segs - n_panels,
            )

        panels_dir = self.config.panels_dir() if hasattr(self.config, "panels_dir") else None
        crop_dir: Path | None = None
        if panels_dir is not None:
            crop_dir = Path(panels_dir) / paper_id / figure_id

        # Read region_img once for crop writes.
        try:
            pil_region: _compat.Image.Image | None = _compat.Image.fromarray(region_img)
        except Exception:  # pragma: no cover - defensive
            pil_region = None

        # Apply by original position so we don't reorder rows the
        # caller already arranged.
        # Map each panel_id to the queue of original row indices
        # that share it. Duplicates are preserved in order so every
        # row gets its own bbox instead of every duplicate sharing
        # the last one (audit 2026-08-19 B-5).
        orig_panel_positions: dict[Any, list[int]] = {}
        for i, r in enumerate(results):
            pid = r.get("panel_id")
            orig_panel_positions.setdefault(pid, []).append(i)

        # Build panel_i -> seg_j assignment.
        # Algorithm (BLOCKER-#4 fix):
        #   1. Two-pass. First pass: hard-pin panels that carry a
        #      2D position hint (``expected_centroid_x`` /
        #      ``expected_centroid_y``) to their closest seg. When
        #      two hinted panels compete for the same seg, the
        #      closer hint wins; the loser falls through to the
        #      rank-distance Hungarian in pass 2.
        #   2. Second pass: Hungarian assignment on the remaining
        #      unhinted panels + unclaimed segs using reading-order
        #      rank distance as the cost. Falls back to identity
        #      index pairing if scipy is unavailable.
        assignment: dict[int, int] = {}

        # Pass 0 (2026-09-14, Beccaro Plate-1 scramble fix): pair rows
        # to segments by the PRINTED panel number read off the plate.
        # Rank distance (pass 2) assumes (y, x) sort == caption label
        # order, which is false on jittered SEM grids — the observed
        # failure assigned caption label 1 to the segment at printed
        # panel 6's position. Reads are evidence; ranks are not.
        ocr_paired: dict[int, str] = {}
        llm_paired: dict[int, str] = {}
        for _i, _r in enumerate(sorted_results):
            _label = _compat._normalize_panel_label(str(_r.get("panel_id") or ""))
            if _label in llm_seg_by_label:
                assignment[_i] = llm_seg_by_label[_label]
                llm_paired[_i] = _label
        if llm_paired:
            _compat.logger.info(
                "Phase 67 bbox recovery: %s/%s paired %d/%d panels by LLM visible labels",
                paper_id,
                figure_id,
                len(llm_paired),
                n_panels,
            )
        claimed_segs: set[int] = set(assignment.values())
        llm_claimed_bboxes = {tuple(segmented[j].bbox) for j in claimed_segs}
        _wanted_labels: set[int] = set()
        for _r in sorted_results:
            try:
                _wanted_labels.add(int(str(_r.get("panel_id")).strip()))
            except (ValueError, TypeError):
                continue
        if _wanted_labels and not llm_panels:
            ocr_candidate_indices = [
                j
                for j in range(n_segs)
                if j not in claimed_segs and tuple(segmented[j].bbox) not in llm_claimed_bboxes
            ]
            ocr_candidates = [segmented[j] for j in ocr_candidate_indices]
            try:
                _ocr_map = (
                    self._ocr_printed_panel_assignments(
                        region_img,
                        ocr_candidates,
                        _wanted_labels,
                        cache_key=(paper_id, figure_id),
                    )
                    if ocr_candidates
                    else {}
                )
            except Exception:  # pragma: no cover - defensive
                _compat.logger.debug(
                    "Phase 67 printed-number pass failed; falling back to ranks",
                    exc_info=True,
                )
                diag_map = getattr(self, "_pass0_diag_by_fig", None)
                if diag_map is None:
                    diag_map = self._pass0_diag_by_fig = {}
                diag = diag_map.setdefault(
                    figure_id, {"digit_tokens": False, "read_failed": False, "labels": []}
                )
                diag["read_failed"] = True
                _ocr_map = {}
            for _i, _r in enumerate(sorted_results):
                if _i in assignment:
                    continue
                try:
                    _lab = int(str(_r.get("panel_id")).strip())
                except (ValueError, TypeError):
                    continue
                if _lab in _ocr_map:
                    local_seg_j, _conf, _text = _ocr_map[_lab]
                    if local_seg_j < 0 or local_seg_j >= len(ocr_candidate_indices):
                        continue
                    seg_j = ocr_candidate_indices[local_seg_j]
                    if seg_j in claimed_segs:
                        continue
                    assignment[_i] = seg_j
                    claimed_segs.add(seg_j)
                    ocr_paired[_i] = _text
            if ocr_paired:
                _compat.logger.info(
                    "Phase 67 bbox recovery: %s/%s paired %d/%d panels by printed-number OCR (%s)",
                    paper_id,
                    figure_id,
                    len(ocr_paired),
                    n_panels,
                    ",".join(
                        f"{sorted_results[_i].get('panel_id')}→#{t}"
                        for _i, t in sorted(ocr_paired.items())[:12]
                    ),
                )

        def _seg_centroid(j: int) -> tuple[float, float]:
            sx, sy, sw, sh = segmented[j].bbox
            return float(sx + sw / 2), float(sy + sh / 2)

        # Pass 1: hard-pin hinted panels.
        # Build (panel_i, best_seg_j, centroid_dist) for every
        # hinted panel, then sort by distance ascending and assign
        # greedily — closest hint gets first pick.
        hint_requests: list[tuple[float, int, int]] = []  # (dist, panel_i, seg_j)
        for i in range(n_panels):
            md_i = sorted_results[i].get("metadata") or {}
            hint_x = md_i.get("expected_centroid_x")
            hint_y = md_i.get("expected_centroid_y")
            if hint_x is None or hint_y is None:
                continue
            best_j = 0
            best_dist = float("inf")
            for j in range(n_segs):
                cx, cy = _seg_centroid(j)
                d = ((hint_x - cx) ** 2 + (hint_y - cy) ** 2) ** 0.5
                if d < best_dist:
                    best_dist = d
                    best_j = j
            hint_requests.append((best_dist, i, best_j))
        # Greedy: closest hint first, each takes its preferred seg
        # unless already taken (then it falls through to pass 2).
        claimed_segs = set(assignment.values())
        for _dist, panel_i, seg_j in sorted(hint_requests):
            if seg_j in claimed_segs:
                continue  # fall through to pass 2
            assignment[panel_i] = seg_j
            claimed_segs.add(seg_j)
        # Remaining panels + segs for pass 2.
        remaining_panels = [i for i in range(n_panels) if i not in assignment]
        remaining_segs = [j for j in range(n_segs) if j not in claimed_segs]

        _diag = (getattr(self, "_pass0_diag_by_fig", None) or {}).get(figure_id) or {}
        _allow_rank_fallback = (
            allow_rank_fallback
            and not llm_panels
            and not _diag.get("digit_tokens")
            and not _diag.get("read_failed")
        )
        if remaining_panels and remaining_segs and _allow_rank_fallback:
            try:
                from scipy.optimize import linear_sum_assignment  # type: ignore

                # Rank distance only — no hint, no centroid.
                cost2 = np.zeros(
                    (len(remaining_panels), len(remaining_segs)),
                    dtype=np.float64,
                )
                # Pre-compute rank order of remaining panels by their
                # original (sorted) index so a panel ranked 5th in
                # the input still maps to the 5th-lowest seg.
                for ii, panel_i in enumerate(remaining_panels):
                    for jj, seg_j in enumerate(remaining_segs):
                        # Rank in the original sorted_results list.
                        cost2[ii, jj] = float(abs(panel_i - seg_j))
                n_p2 = len(remaining_panels)
                n_s2 = len(remaining_segs)
                if n_p2 != n_s2:
                    side = max(n_p2, n_s2)
                    pad = np.full((side, side), 1e9, dtype=np.float64)
                    pad[:n_p2, :n_s2] = cost2
                    rows_idx, cols_idx = linear_sum_assignment(pad)
                    for r_idx, c_idx in zip(rows_idx, cols_idx):
                        if r_idx < n_p2 and c_idx < n_s2:
                            pi = remaining_panels[int(r_idx)]
                            sj = remaining_segs[int(c_idx)]
                            assignment[pi] = sj
                else:
                    rows_idx, cols_idx = linear_sum_assignment(cost2)
                    for r_idx, c_idx in zip(rows_idx, cols_idx):
                        pi = remaining_panels[int(r_idx)]
                        sj = remaining_segs[int(c_idx)]
                        assignment[pi] = sj
            except ImportError:
                # scipy unavailable — fall back to reading-order
                # index pairing on the remaining (preserves
                # historical behaviour for air-gapped installs).
                for ii, panel_i in enumerate(remaining_panels):
                    if ii < len(remaining_segs):
                        assignment[panel_i] = remaining_segs[ii]

        if remaining_panels and not _allow_rank_fallback:
            _compat.logger.warning(
                "Phase 67 bbox recovery: %s/%s leaving %d panels unassigned rather than "
                "using unsafe rank pairing",
                paper_id,
                figure_id,
                len(remaining_panels),
            )

        assigned_orig_indices: set[int] = set()
        for panel_i, seg_i in sorted(assignment.items()):
            sorted_r = sorted_results[panel_i]
            pid = sorted_r.get("panel_id")
            queue = orig_panel_positions.get(pid)
            if not queue:
                continue
            orig_i = queue.pop(0)
            assigned_orig_indices.add(orig_i)
            orig_r = results[orig_i]
            seg = segmented[seg_i]
            x, y, w, h = seg.bbox
            # Clip to image bounds defensively.
            x = max(0, min(int(x), w_img - 1))
            y = max(0, min(int(y), h_img - 1))
            w = max(1, min(int(w), w_img - x))
            h = max(1, min(int(h), h_img - y))
            # 2026-09-29 (bbox format unification): emit CORNER coordinates.
            # seg.bbox is (x, y, w, h) from segmentation.py; the dataset
            # standard is corners [x1, y1, x2, y2] (F4 canonical form).
            # The old [x, y, w, h] emission made 57% of new rows read as
            # inverted rectangles downstream.
            new_bbox = [x, y, x + w, y + h]
            orig_r["bbox"] = new_bbox
            md = orig_r.get("metadata") or {}
            md["panel_id_source"] = "phase67_segmentation_recovery"
            # 2026-09-14: record HOW this crop was paired to its label.
            # printed_number_ocr = the printed label was read back off
            # the plate (evidence); hint/rank = positional inference
            # (unverifiable — flag for review).
            if panel_i in llm_paired:
                md["association_method"] = "llm_visible_label"
                md["llm_visible_label"] = str(llm_paired[panel_i])
            elif panel_i in ocr_paired:
                md["association_method"] = "printed_number_ocr"
                md["printed_label_read"] = ocr_paired[panel_i]
                # P2a: the printed label WAS read off the plate — record
                # it so the converter's missing_printed_panel_id review
                # reason doesn't fire on evidence-backed rows.
                md.setdefault("printed_panel_id", str(ocr_paired[panel_i]))
            else:
                md["association_method"] = "positional_fallback"
                # A single-label single-segment figure has nothing to
                # scramble against - positional pairing is the only
                # possible (and correct) assignment. Flag only real
                # multi-panel grids where the order was unverifiable.
                if n_panels > 1 or n_segs > 1:
                    _diag = (getattr(self, "_pass0_diag_by_fig", None) or {}).get(figure_id) or {}
                    if not _diag.get("digit_tokens") and not _diag.get("read_failed"):
                        # 2026-09-14 (P2a): the full-plate read (primary +
                        # fallback backends) found NO printed digits
                        # anywhere — e.g. Bragin 2025 Plate I carries no
                        # panel numbers at all, only specimens and scale
                        # bars. Caption/reading order is then the only
                        # possible pairing: expected behaviour, not an
                        # unverifiable guess, so no review flag.
                        md["association_method"] = "caption_order_positional"
                    else:
                        # Digits exist on this plate but this label was
                        # not among the clean reads (or the OCR read
                        # crashed) — the order really is unverifiable.
                        md.setdefault("needs_review", True)
                        reasons = list(md.get("review_reasons") or [])
                        if "positional_panel_association" not in reasons:
                            reasons.append("positional_panel_association")
                        md["review_reasons"] = reasons
            orig_r["metadata"] = md
            # Write crop if possible.
            if pil_region is not None and crop_dir is not None:
                try:
                    crop_dir.mkdir(parents=True, exist_ok=True)
                    crop = pil_region.crop((x, y, x + w, y + h))
                    # Use the original panel index (0-based) + 1 so
                    # the file numbering matches the historical layout
                    # (``panel_01.png`` for the first row of the input
                    # ``results`` list). Using the post-Hungarian seg
                    # index would re-number panels when the assignment
                    # permutes, breaking downstream consumers that
                    # expect the row order to match the input order.
                    panel_idx = orig_i + 1
                    crop_path = crop_dir / f"panel_{panel_idx:02d}.png"
                    crop.save(str(crop_path), "PNG")
                    orig_r["panel_path"] = str(crop_path)
                except Exception as exc:  # pragma: no cover - defensive
                    _compat.logger.debug(
                        "Phase 67 bbox recovery: crop write failed for %s/%s panel=%s: %s",
                        paper_id,
                        figure_id,
                        pid,
                        exc,
                    )
        for idx, row in enumerate(results):
            if idx in assigned_orig_indices:
                continue
            metadata = row.setdefault("metadata", {})
            metadata["needs_review"] = True
            reasons = list(metadata.get("review_reasons") or [])
            if "panel_label_unresolved" not in reasons:
                reasons.append("panel_label_unresolved")
            metadata["review_reasons"] = reasons
        return results
