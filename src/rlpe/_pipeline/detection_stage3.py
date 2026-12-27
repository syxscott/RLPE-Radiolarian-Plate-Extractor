from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _compat


def _stage3_should_overwrite(row: dict[str, Any]) -> bool:
    metadata = row.get("metadata") or {}
    if not row.get("panel_path"):
        return True
    if metadata.get("association_method") in {"positional_fallback", "caption_order_positional"}:
        return True
    return "positional_panel_association" in (metadata.get("review_reasons") or [])


class DetectionStage3Mixin:
    if TYPE_CHECKING:
        config: Any

    def _apply_stage3_bbox_crops(
        self,
        results: list[dict[str, Any]],
        paper_id: str,
    ) -> list[dict[str, Any]]:
        """Round-4 P2-5: enrich each result row with LLM Stage 3 bbox + crop.

        For each result row whose ``figure_id`` matches a figure whose
        ``llm_diag["stage3_panels"]`` is non-empty, crop each panel's
        image region to ``output/panels/{paper_id}/{figure_id}/``,
        stamp the resulting crop path on the row's
        ``metadata.llm_stage3_panel_path`` and ``panel_path`` (only
        when the existing ``panel_path`` is None — we never overwrite
        a richer classical CV path), and bump the ``panel_id_source``
        tag to ``"llm_vision"`` so the web UI can show a "vision
        verified" badge.

        This is purely additive: rows that don't match a Stage 3
        figure are passed through unchanged. Bbox / panel_id
        rewrites only happen for rows where LLM already pinned a
        ``visible_label`` that matches the row's panel_id; otherwise
        we leave the row alone (the panel_id came from a different
        source we trust more).

        Parameters
        ----------
        results : list[dict[str, Any]]
            Output rows from the per-figure loop.
        paper_id : str
            Stable paper id; used to namespace the crop directory.
        """
        crops_dir = self.config.figures_dir() / "llm_crops" / paper_id
        crops_dir.mkdir(parents=True, exist_ok=True)

        # Index figures that have stage3 panels by figure_id.
        figure_to_panels: dict[str, list[dict[str, Any]]] = {}
        figure_to_plate: dict[str, str] = {}
        figure_id_to_rows: dict[str, list[dict[str, Any]]] = {}
        for r in results:
            md = r.get("metadata") or {}
            stage3 = (md.get("llm_diagnostic") or {}).get("stage3_panels") or []
            if stage3:
                figure_to_panels[r.get("figure_id")] = stage3
            # Track the first plate image we find for each figure so
            # the YOLO fallback below can re-use it. Priority is
            # plate-level image first (figure_image_path / primary_image
            # / image_path), panel_path LAST — a panel crop is the
            # wrong input for YOLO (it would re-detect crops of crops).
            # Audit 2026-08-16 (C1): the previous order put panel_path
            # first, which silently fed tiny crops into YOLO.
            fid = r.get("figure_id")
            plate = (
                md.get("figure_image_path")
                or md.get("primary_image")
                or md.get("image_path")
                or r.get("panel_path")
            )
            if fid and plate and fid not in figure_to_plate:
                figure_to_plate[fid] = plate
            # Group rows by figure_id for the YOLO synthesiser.
            # Audit 2026-08-16 (C2): the synthesiser uses each row's
            # actual ``panel_id`` so the matcher in
            # ``_apply_stage3_bbox_crops`` finds a match.
            if fid:
                figure_id_to_rows.setdefault(fid, []).append(r)

        # Audit 2026-08-16 (Plan C): YOLO fallback. When LLM stage 3
        # returned zero panels for a figure but YOLO is enabled, run
        # YOLO on the plate image and synthesise stage3 panel records
        # so the rest of this method (panel-id matching, crop write,
        # panel_path stamp) still produces useful output. Without
        # this fallback a paper that exhausts the LLM quota, or whose
        # plates the vision model declines to segment, would silently
        # lose the bbox crop pass — the existing rows keep their
        # (possibly stale) panel_path and ``panel_id_source`` stays
        # at "legacy".
        if not figure_to_panels:
            figure_to_panels = self._yolo_fallback_for_stage3(
                figure_to_plate,
                paper_id,
                crops_dir,
                # Audit 2026-08-16 (C2): pass per-figure row lists so
                # the synthesised stage3 panels can carry the
                # existing rows' panel_ids — the matcher in
                # ``_apply_stage3_bbox_crops`` keys on panel_id /
                # visible_label, and YOLO has no labels. Without
                # this, every synthesised panel_id was "P{i}" while
                # every row's panel_id was "1", "2", "a" → zero
                # matches → the whole fallback produced no effect.
                figure_id_to_rows=figure_id_to_rows,
            )

        if not figure_to_panels:
            return results

        for r in results:
            fig_id = r.get("figure_id")
            panels = figure_to_panels.get(fig_id)
            if not panels:
                continue
            md = r.setdefault("metadata", {})
            # The current row's panel_id must match one of the stage3
            # boxes for us to consider rewriting. Stage 3 boxes have
            # ``panel_id`` like "P1", "P2", … or the visible_label
            # the model inferred (e.g. "A").
            row_pid = r.get("panel_id") or ""
            row_pid_norm = _compat._normalize_panel_label(row_pid) if row_pid else ""
            matched = next(
                (
                    p
                    for p in panels
                    if (
                        p.get("visible_label") == row_pid
                        or p.get("visible_label") == row_pid_norm
                    )
                ),
                None,
            )
            matched_via_visible = matched is not None
            if matched is None:
                matched = next(
                    (
                        p
                        for p in panels
                        if not p.get("visible_label")
                        and (
                            p.get("panel_id") == row_pid
                            or p.get("panel_id") == row_pid_norm
                        )
                    ),
                    None,
                )
            if matched is None:
                continue
            bbox = matched.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            # 2026-10-21 (bug audit H1): this site consumes
            # ``llm_diagnostic["stage3_panels"]`` — and BOTH producers
            # of that structure write ``[x, y, w, h]`` (width/height)
            # pixel boxes:
            #   * the LLM path: ``PanelBox.bbox`` is ``_coerce_bbox``'s
            #     ``(x_px, y_px, w_px, h_px)`` (semantic_engine.py);
            #   * the YOLO fallback: its docstring states
            #     "bbox — [x, y, w, h] in plate-image pixels".
            #
            # It used to run the CORNER-form normalizer
            # ``normalize_bbox`` over that xywh data and then unpack
            # the result as xywh — two format errors stacked:
            #   normalize_bbox([500, 300, 200, 150])  ->  [200,150,500,300]
            #   x, y, w, h = ...                        ->  x=200 y=150 w=500 h=300
            #   crop = im.crop((x, y, x + w, y + h))   ->  (200,150)-(700,450)
            # i.e. the crop was neither the LLM's box nor a sane
            # rectangle — it was silently wrong.
            #
            # Fixed: normalize in the format we actually have (xywh),
            # keeping the crop math xywh end-to-end.
            bbox = _compat._normalize_bbox_xywh(bbox)
            if bbox is None:
                continue
            # The plate image MUST be plate-level (not a panel crop) to
            # slice from — bbox coords are relative to the plate. The
            # classical CV stage stores the plate on
            # ``metadata.figure_image_path`` / ``metadata.primary_image``
            # when running with the OpenDataLoader path. ``panel_path``
            # is a last-resort fallback only (the YOLO path may not
            # have set the plate-level keys). Audit 2026-08-16 (C1):
            # the previous order put ``panel_path`` first, which made
            # the bbox slice operate on a small crop and produced
            # visibly wrong bboxes downstream.
            plate_path = (
                md.get("figure_image_path")
                or md.get("primary_image")
                or md.get("image_path")
                or r.get("panel_path")
            )
            if not plate_path:
                continue
            try:
                from PIL import Image as _PILImage

                plate_p = Path(plate_path)
                if not plate_p.is_file():
                    continue
                with _PILImage.open(plate_p) as im:
                    px_w, px_h = im.size
                    x, y, w, h = (int(v) for v in bbox)
                    x = max(0, min(x, px_w - 1))
                    y = max(0, min(y, px_h - 1))
                    w = max(1, min(w, px_w - x))
                    h = max(1, min(h, px_h - y))
                    crop = im.crop((x, y, x + w, y + h))
                    crop_filename = f"{row_pid or 'panel'}.png"
                    crop_path = crops_dir / fig_id / crop_filename
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    crop.save(crop_path, "PNG")
            except Exception as exc:  # pragma: no cover - defensive
                _compat.logger.warning(
                    "Stage 3 crop failed for %s/%s: %s",
                    paper_id,
                    fig_id,
                    exc,
                )
                continue

            # Persist the bbox + crop path + source tag.
            md["llm_stage3_bbox"] = list(bbox)
            md["llm_stage3_visible_label"] = matched.get("visible_label")
            md["llm_stage3_panel_path"] = str(crop_path)
            if _stage3_should_overwrite(r):
                r["panel_path"] = str(crop_path)
                r["bbox"] = [x, y, x + w, y + h]
                md["panel_path_source"] = "llm_stage3_crop"
                md["association_method"] = (
                    "llm_visible_label" if matched_via_visible else "llm_panel_id"
                )
            # Bump panel_id_source so the downstream consumer can tell
            # this row was verified by Stage 3 vision (vs caption or
            # image OCR). The previous round left every row at
            # "legacy" because the diag info wasn't lifted.
            #
            # Audit 2026-08-16 (Plan C): honour the synthesised
            # ``source`` field so YOLO-fallback detections are
            # tagged "yolo_fallback" instead of being mis-attributed
            # to LLM vision.
            stage3_source = matched.get("source") or "llm_vision"
            md["panel_id_source"] = stage3_source
            md["stage3_confidence"] = matched.get("confidence")
            r["metadata"] = md
        return results

    def _yolo_fallback_for_stage3(
        self,
        figure_to_plate: dict[str, str],
        paper_id: str,
        crops_dir: Path,
        figure_id_to_rows: dict[str, list[dict[str, Any]]] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Synthesise Stage 3 panel records from YOLO when LLM vision returns [].

        Audit 2026-08-16 (Plan C): previously, when LLM vision stage 3
        returned zero panels for a figure (quota exhausted, model
        refused, network failure, …), the bbox crop pass in
        ``_apply_stage3_bbox_crops`` short-circuited and the rows
        kept their existing panel_path / panel_id_source = "legacy".
        This helper runs YOLO on the plate image and produces
        stage3_panel-shaped dicts so the crop pass produces output.

        Requirements:
        - ``self.config.use_yolo_figures`` must be True
        - ``self.config.yolo_model_path`` must point to a valid .pt

        Returns
        -------
        dict[str, list[dict]]
            Mapping ``figure_id -> [stage3_panel, ...]``. Empty dict
            if YOLO is disabled / not configured / produced no
            detections, so the caller can fall through to its
            existing early-return path.

        Each synthesised stage3_panel dict matches the LLM shape:
            ``panel_id``      — synthetic id "P1", "P2", …
            ``bbox``          — [x, y, w, h] in plate-image pixels
            ``visible_label`` — None (YOLO doesn't emit labels)
            ``morphology``    — None
            ``confidence``    — float from YOLO detection
            ``source``        — "yolo_fallback" (audit tag)
        """
        if not self.config.use_yolo_figures:
            return {}
        yolo_path = self.config.yolo_model_path
        if not yolo_path:
            return {}
        try:
            from ..layout import PageRecord, detect_figure_regions_yolo
        except ImportError:
            return {}
        out: dict[str, list[dict[str, Any]]] = {}
        for fig_id, plate_path in figure_to_plate.items():
            plate_p = Path(plate_path)
            if not plate_p.is_file():
                continue
            try:
                # Re-use detect_figure_regions_yolo's PageRecord shim.
                # It writes crops into ``plate_p.parent / "regions"``
                # and returns FigureRegion objects with bbox + score.
                page = PageRecord(
                    page_index=0,
                    image_path=str(plate_p),
                    text="",
                )
                regions = detect_figure_regions_yolo(
                    page,
                    model_path=yolo_path,
                    conf=self.config.yolo_conf_threshold,
                    iou=self.config.yolo_iou_threshold,
                )
            except Exception as exc:  # pragma: no cover - defensive
                _compat.logger.warning(
                    "Stage 3 YOLO fallback failed for paper=%s fig=%s: %s",
                    paper_id,
                    fig_id,
                    exc,
                )
                continue
            if not regions:
                continue
            # Audit 2026-08-16 (C2): use the actual rows' panel_ids
            # for the synthesised panels, sorted by reading order
            # (top-to-bottom, then left-to-right) so the existing
            # matcher in ``_apply_stage3_bbox_crops`` finds a hit.
            # YOLO regions are already in detection-confidence order;
            # we sort by ``(bbox.y, bbox.x)`` to mimic reading order.
            sorted_regions = sorted(regions, key=lambda r: (int(r.bbox[1]), int(r.bbox[0])))
            figure_rows = (figure_id_to_rows or {}).get(fig_id, [])
            # Rows may have panel_ids in any order — sort them by
            # the same reading order heuristic (no bbox on rows, so
            # use panel_id ordinal position as the tiebreaker).
            sorted_rows = sorted(
                figure_rows,
                key=lambda r: (
                    # Top-to-bottom via page_index when available
                    int((r.get("metadata") or {}).get("page_index") or 0),
                    str(r.get("panel_id") or ""),
                ),
            )
            panels: list[dict[str, Any]] = []
            for i, region in enumerate(sorted_regions):
                # Pick the row at this ordinal position so the
                # synthesised stage3 panel can carry the same
                # ``panel_id`` (and ``visible_label`` as a backup).
                row_pid = ""
                row_visible = None
                if i < len(sorted_rows):
                    matched_row = sorted_rows[i]
                    row_pid = str(matched_row.get("panel_id") or "")
                    row_visible = (
                        (matched_row.get("metadata") or {}).get("label_text") or row_pid or None
                    )
                else:
                    # More YOLO detections than rows → synthesise a
                    # ``P{i+1}`` placeholder. The matcher will not
                    # find a hit, but the crop + bbox stamp still
                    # happens so the operator can review the new
                    # detection in the GUI.
                    row_pid = f"P{i + 1}"
                    row_visible = None
                panels.append(
                    {
                        "panel_id": row_pid,
                        "bbox": list(region.bbox),
                        "visible_label": row_visible,
                        "morphology": None,
                        "confidence": float(region.score),
                        "source": "yolo_fallback",
                    }
                )
            out[fig_id] = panels
            _compat.logger.info(
                "Stage 3 YOLO fallback: paper=%s fig=%s detected %d panels (matched to %d rows)",
                paper_id,
                fig_id,
                len(panels),
                len(sorted_rows),
            )
        return out
