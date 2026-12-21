from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.pipeline")

from typing import Any

import numpy as np


class DetectionMixin:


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
                        p.get("panel_id") == row_pid
                        or p.get("panel_id") == row_pid_norm
                        or p.get("visible_label") == row_pid
                        or p.get("visible_label") == row_pid_norm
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

                plate_p = _compat.Path(plate_path)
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
            # Only override panel_path when nothing better exists.
            if not r.get("panel_path"):
                r["panel_path"] = str(crop_path)
                md["panel_path_source"] = "llm_stage3_crop"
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
        crops_dir: _compat.Path,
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
            plate_p = _compat.Path(plate_path)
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


    # ----- speed fix D: shared plate-OCR token cache -----------------------
    # Pass-0 (printed-number pairing) and the read-back verifier OCR the
    # SAME plate image with the same recognize_panel(whole_plate) call.
    # Cache the final token set per (paper_id, figure_id) so the second
    # consumer skips the imread + full-plate OCR entirely.

    @staticmethod
    def _plate_ocr_image_hash(image: _compat.np.ndarray) -> str:
        """Content fingerprint used to reject stale plate-OCR cache hits."""
        import hashlib

        # 2026-12-14 (pipeline_a P2-6): ``ascontiguousarray(image).tobytes()``
        # copied the WHOLE plate (~36 MB for 4000x3000x3) on every call, on top
        # of the array the caller already holds. The digest only has to reject a
        # stale cache entry for the same (paper_id, figure_id), so a strided
        # subsample plus the shape/dtype is both sufficient and ~50x cheaper.
        # The stride is fixed, so the same array always hashes the same way.
        sampled = _compat.np.ascontiguousarray(image[::7, ::7])
        # ``int(image.sum())`` is a full-array reduction (no 36 MB copy) and makes
        # the digest sensitive to EVERY pixel, including the ones the 7x7 stride
        # skips - the subsample alone would miss a one-pixel edit.
        header = f"{image.shape}:{image.dtype}:{int(image.sum())}".encode()
        payload = header + sampled.tobytes()
        return hashlib.sha1(payload, usedforsecurity=False).hexdigest()


    def _plate_ocr_tokens_cache_get_entry(self, key: tuple[str, str] | None):
        """Return the cache entry (normalised to a dict) for ``key``.

        Task 4.2 (2026-12-19): entries also carry the plate ``image``
        ndarray so the read-back verifier does not re-``imread`` the file.
        Entries written before this change stored a bare token list; they
        are normalised to ``{"tokens": ..., "image_hash": None, "image": None}``
        so callers can always read ``entry["image"]``.
        """
        if not key:
            return None
        # class-level lock: bare instances (object.__new__ in tests) skip
        # __init__, so instance attributes may not exist
        with _compat.RadiolarianPipeline._PLATE_OCR_CACHE_LOCK:
            cache = getattr(self, "_plate_ocr_tokens_cache", None)
            if not isinstance(cache, dict):
                return None
            entry = cache.get(key)
            if entry is None:
                return None
            if isinstance(entry, dict):
                return entry
            # Legacy list entries remain readable; no fingerprint/image.
            return {"tokens": entry, "image_hash": None, "image": None}


    def _plate_ocr_tokens_cache_get(
        self, key: tuple[str, str] | None, image_hash: str | None = None
    ):
        entry = self._plate_ocr_tokens_cache_get_entry(key)
        if entry is None:
            return None
        if image_hash is not None and entry.get("image_hash") != image_hash:
            return None
        return entry.get("tokens")


    def _plate_ocr_tokens_cache_put(
        self,
        key: tuple[str, str] | None,
        tokens: list[Any],
        image_hash: str | None = None,
        image: np.ndarray | None = None,
    ) -> None:
        if not key or tokens is None:
            return
        with _compat.RadiolarianPipeline._PLATE_OCR_CACHE_LOCK:
            cache = getattr(self, "_plate_ocr_tokens_cache", None)
            if not isinstance(cache, dict):
                cache = {}
                self._plate_ocr_tokens_cache = cache
            if image is not None:
                # Keep at most ONE plate ndarray in the process-wide cache:
                # full plates are tens of MB and entries are never evicted.
                # The read-back verifier only consumes it right after pass-0;
                # any older entry falls back to the bounded decode cache.
                for other_key, other in cache.items():
                    if (
                        other_key != key
                        and isinstance(other, dict)
                        and other.get("image") is not None
                    ):
                        other["image"] = None
            cache[key] = {"tokens": tokens, "image_hash": image_hash, "image": image}


    def _ocr_printed_panel_assignments(
        self,
        region_img: np.ndarray,
        segmented: list[Any],
        wanted_labels: set[int],
        cache_key: tuple[str, str] | None = None,
    ) -> dict[int, tuple[int, float, str]]:
        """Read the PRINTED panel numbers on a plate and map them to
        detected segments.

        2026-09-14 (Beccaro Plate-1 scramble root cause): Phase 67
        paired caption labels with OpenCV segments by reading-order
        RANK distance — rows sorted by numeric label vs segments sorted
        (y, x). On a jittered SEM grid those two orders disagree (the
        topmost-by-y segment was printed panel 6, not printed panel 1),
        so every crop was mislabeled. The plates of most radiolarian
        papers carry the printed number ON or NEXT TO each specimen, so
        read the numbers back and pair by VALUE:

        for each OCR token that reads as a wanted caption label, claim
        the segment containing the token's center (else the nearest
        segment). Tokens are consumed highest-confidence first, and a
        segment already claimed by a stronger read is not stolen.

        Returns ``{label_int: (seg_index, confidence, token_text)}``.
        Purely evidence-based — falls back to the historical rank
        pairing for plates without readable printed numbers, with the
        rows flagged ``association_method`` so the uncertainty stays
        visible downstream.
        """
        assignments: dict[int, tuple[int, float, str]] = {}
        # 2026-09-14 (P2a): per-call diagnostic consumed by the
        # association_method stamper — distinguishes "the plate carries
        # NO printed numbers" (caption-order pairing is the only and
        # expected outcome) from "digits exist but pairing failed"
        # (genuinely unverifiable → review) from "OCR read crashed"
        # (unknown → review).
        # 2026-09-17 (self-review): keyed by figure_id — parallel figure
        # workers overwrote the single shared slot, stamping the wrong
        # association_method on other figures' rows.
        _diag_key = (cache_key or ("_", "_"))[1]
        self._pass0_diag_by_fig[_diag_key] = {"digit_tokens": False, "read_failed": False}
        pass0_diag = self._pass0_diag_by_fig[_diag_key]
        if region_img is None or not segmented or not wanted_labels:
            return assignments
        ocr = getattr(self, "ocr", None)
        if ocr is None:
            return assignments
        h_img, w_img = region_img.shape[:2]
        _image_hash = self._plate_ocr_image_hash(region_img)

        def _has_digit_tokens(toks: list[Any]) -> bool:
            return any((t.text or "").strip().strip(".,;:()[]").isdigit() for t in (toks or []))

        digit_tokens_seen = False
        # 2026-09-17 (speed fix D): the read-back verifier re-OCRs the same
        # plate image later in the same process. On a cache hit, skip both
        # the primary read and the fallback read entirely.
        _cached = self._plate_ocr_tokens_cache_get(cache_key, image_hash=_image_hash)
        if _cached is not None:
            tokens = _cached
            digit_tokens_seen = _has_digit_tokens(tokens)
        else:
            tokens = None
        if tokens is None:
            try:
                tokens = ocr.recognize_panel(region_img, (0, 0, int(w_img), int(h_img)))
                digit_tokens_seen = _has_digit_tokens(tokens)
            except Exception:
                pass0_diag["read_failed"] = True
                _compat.logger.debug(
                    "printed-number OCR failed; falling back to rank pairing",
                    exc_info=True,
                )
                return assignments

        # 2026-09-14 (overfitting audit follow-up): the EasyOCR retry is
        # only meaningful when the PRIMARY backend is the known-broken
        # PaddleOCR build. Gating on the real backend attribute keeps
        # mocked OCR (tests) and non-paddle primaries from triggering a
        # heavyweight native model load on the no-tokens path — an EasyOCR
        # init inside pytest killed the suite via a torch/VGG access
        # violation on the hybrid-CPU dev box.
        fb_backend_name = str(
            self.config.extra.get("ocr_digit_fallback_backend", "easyocr") or ""
        ).strip()
        # 2026-09-14 (P0 fix): the retry is meaningful ONLY when the
        # PRIMARY backend is the known-broken PaddleOCR build (onednn
        # executor silently yields 0 tokens on some hosts) AND the
        # configured fallback differs from the primary. The previous
        # condition compared the primary against the FALLBACK name
        # ("easyocr"), which is inverted — under the default
        # paddleocr-primary config the retry branch was dead code, so
        # every plate fell back to rank pairing even when EasyOCR could
        # read the printed digits cleanly (observed: Danelian 19/23
        # digits, Boughdiri 21 digits, all lost).
        _primary_backend = str(getattr(ocr, "backend", "") or "")
        fb = None  # constructed lazily inside the gate branch only
        if (
            not digit_tokens_seen
            and fb_backend_name
            and _primary_backend == "paddleocr"
            and fb_backend_name != _primary_backend
        ):
            fb = getattr(self, "_ocr_digit_fallback_backend", None)
            if fb is None:
                # 2026-09-17 (self-review): heavyweight EasyOCR init — two
                # parallel workers must not both build it.
                with _compat.RadiolarianPipeline._PLATE_OCR_CACHE_LOCK:
                    fb = getattr(self, "_ocr_digit_fallback_backend", None)
                    if fb is None:
                        try:
                            from ..ocr import OCRBackend

                            fb = OCRBackend(
                                backend=fb_backend_name,
                                isolated=bool(self.config.extra.get("ocr_isolated", True)),
                                ocr_call_timeout_sec=int(
                                    self.config.extra.get("ocr_call_timeout_sec", 120)
                                ),
                            )
                        except Exception:
                            fb = False  # sentinel: unavailable, don't retry
                        self._ocr_digit_fallback_backend = fb
            if fb:
                try:
                    tokens = fb.recognize_panel(region_img, (0, 0, int(w_img), int(h_img)))
                    digit_tokens_seen = _has_digit_tokens(tokens)
                except Exception:
                    pass0_diag["read_failed"] = True
                    _compat.logger.debug("printed-number EasyOCR fallback failed", exc_info=True)
                    return assignments
        # 2026-09-17 (speed fix D): store the FINAL token set (primary or
        # fallback) so the read-back verifier reuses it without re-OCR.
        self._plate_ocr_tokens_cache_put(
            cache_key, tokens, image_hash=_image_hash, image=region_img
        )

        def _seg_contains(j: int, cx: float, cy: float) -> bool:
            sx, sy, sw, sh = segmented[j].bbox
            return sx <= cx <= sx + sw and sy <= cy <= sy + sh

        def _seg_dist(j: int, cx: float, cy: float) -> float:
            sx, sy, sw, sh = segmented[j].bbox
            dx = max(sx - cx, 0, cx - (sx + sw))
            dy = max(sy - cy, 0, cy - (sy + sh))
            return (dx * dx + dy * dy) ** 0.5

        # Collect reads: (label, confidence, token_text, seg_j) — the
        # segment is the token's containing segment, else the nearest.
        reads: list[tuple[float, int, str, int]] = []
        for tok in tokens or []:
            text = (tok.text or "").strip().strip(".,;:()[]")
            if not text.isdigit():
                continue
            norm = _compat._normalize_panel_label(text)
            if not norm or not norm.isdigit():
                continue
            label = int(norm)
            if label not in wanted_labels:
                continue
            tx, ty, tw, th = tok.bbox
            cx, cy = tx + tw / 2, ty + th / 2
            best_j, best_d = None, float("inf")
            for j in range(len(segmented)):
                if _seg_contains(j, cx, cy):
                    best_j, best_d = j, -1.0
                    break
                d = _seg_dist(j, cx, cy)
                if d < best_d:
                    best_j, best_d = j, d
            if best_j is not None:
                reads.append((float(tok.confidence), label, tok.text, best_j))

        # Highest-confidence read first; a label already assigned keeps
        # its first (strongest) read; a seg already claimed by a
        # stronger read is not stolen.
        # 2026-09-14 (overfitting audit): a segment that received reads
        # of DIFFERENT wanted labels is ambiguous — typically a scale
        # bar ("10 um") sitting in the same panel as a true printed
        # label, or a stray digit. Distrust the whole segment: drop it
        # from pass-0 eligibility so its label falls through to the
        # corner-zoom pass / rank fallback instead of being claimed by
        # whichever read happened to sort first.
        reads_by_seg: dict[int, set[int]] = {}
        for _conf, _label, _text, _seg in reads:
            reads_by_seg.setdefault(_seg, set()).add(_label)
        conflicted_segs = {seg for seg, labs in reads_by_seg.items() if len(labs) > 1}

        claimed_labels: set[int] = set()
        claimed_segs: set[int] = set()
        for conf, label, text, seg_j in sorted(reads, key=lambda r: -r[0]):
            if label in claimed_labels or seg_j in claimed_segs:
                continue
            if seg_j in conflicted_segs:
                continue
            claimed_labels.add(label)
            claimed_segs.add(seg_j)
            assignments[label] = (seg_j, float(conf), text)

        # Consistency gate: printed-number pairing is only trusted when
        # a clear MAJORITY of the caption labels were read cleanly. A
        # plate where 1-2 reads survived is far more likely noise
        # (scale bars, misreads) than signal - abandon pass 0 entirely
        # and let the flagged positional fallback handle it.
        # Second pass — corner zoom for panels the full-plate read
        # missed. Full-plate OCR drops small/edge-corner digits (the
        # Beccaro '1' sits flush against the plate's top-left edge);
        # recognize_panel_label pads + zooms the panel's corner band
        # and reads them reliably. Only UNCLAIMED segments are tried,
        # and only reads landing in the wanted label set are trusted.
        read_backend = ocr
        if not digit_tokens_seen and fb:
            read_backend = fb
        unclaimed_segs = [j for j in range(len(segmented)) if j not in claimed_segs]
        for j in unclaimed_segs:
            sx, sy, sw, sh = segmented[j].bbox
            try:
                corner_tokens = (
                    read_backend.recognize_panel_label(
                        region_img, (int(sx), int(sy), int(sw), int(sh)), label_corner="adaptive"
                    )
                    or []
                )
            except Exception:
                continue
            best = None
            for t in corner_tokens:
                text = (t.text or "").strip().strip(".,;:()[]")
                if not text.isdigit():
                    continue
                norm = _compat._normalize_panel_label(text)
                if not norm or not norm.isdigit():
                    continue
                lab = int(norm)
                if lab in wanted_labels and lab not in claimed_labels:
                    # astroid cannot correlate the `best is None` guard with the union
                    if best is None or t.confidence > best[0]:  # pylint: disable=unsubscriptable-object
                        best = (float(t.confidence), lab, text)
            if best is not None:
                conf, lab, text = best
                assignments[lab] = (j, conf, text)
                claimed_labels.add(lab)
                claimed_segs.add(j)

        # Consistency gate (after the corner pass so corner reads count
        # toward coverage): printed-number pairing is only trusted when
        # a clear MAJORITY of the caption labels were read cleanly. A
        # plate with only 1-2 surviving reads is far more likely noise
        # (scale bars, misreads) than signal - abandon pass 0 entirely
        # and let the flagged positional fallback handle it.
        # Floor of 1 keeps small plates (2 labels) viable at 50%.
        _min_trusted = max(1, -(-len(wanted_labels) // 2))
        if len(assignments) < _min_trusted:
            _compat.logger.debug(
                "printed-number pass: only %d/%d labels paired cleanly "
                "(min %d) - discarding; falling back to rank pairing",
                len(assignments),
                len(wanted_labels),
                _min_trusted,
            )
            pass0_diag["digit_tokens"] = digit_tokens_seen or bool(assignments)
            pass0_diag["assignments"] = len(assignments)
            return {}
        pass0_diag["digit_tokens"] = digit_tokens_seen or bool(assignments)
        pass0_diag["assignments"] = len(assignments)
        return assignments


    def _recover_bboxes_via_segmentation(
        self,
        results: list[dict[str, Any]],
        region_img: _compat.np.ndarray | None,
        paper_id: str,
        figure_id: str,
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

        # All placeholder — run segmentation.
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

        if not segmented:
            _compat.logger.debug(
                "Phase 67 bbox recovery: segmentation returned 0 panels for %s/%s",
                paper_id,
                figure_id,
            )
            return results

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
        crop_dir: _compat.Path | None = None
        if panels_dir is not None:
            crop_dir = _compat.Path(panels_dir) / paper_id / figure_id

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
        _wanted_labels: set[int] = set()
        for _r in sorted_results:
            try:
                _wanted_labels.add(int(str(_r.get("panel_id")).strip()))
            except (ValueError, TypeError):
                continue
        if _wanted_labels:
            try:
                _ocr_map = self._ocr_printed_panel_assignments(
                    region_img, segmented, _wanted_labels, cache_key=(paper_id, figure_id)
                )
            except Exception:  # pragma: no cover - defensive
                _compat.logger.debug(
                    "Phase 67 printed-number pass failed; falling back to ranks",
                    exc_info=True,
                )
                _ocr_map = {}
            for _i, _r in enumerate(sorted_results):
                try:
                    _lab = int(str(_r.get("panel_id")).strip())
                except (ValueError, TypeError):
                    continue
                if _lab in _ocr_map:
                    _seg_j, _conf, _text = _ocr_map[_lab]
                    assignment[_i] = _seg_j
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
        claimed_segs: set[int] = set(assignment.values())
        for _dist, panel_i, seg_j in sorted(hint_requests):
            if seg_j in claimed_segs:
                continue  # fall through to pass 2
            assignment[panel_i] = seg_j
            claimed_segs.add(seg_j)
        # Remaining panels + segs for pass 2.
        remaining_panels = [i for i in range(n_panels) if i not in assignment]
        remaining_segs = [j for j in range(n_segs) if j not in claimed_segs]

        if remaining_panels and remaining_segs:
            try:
                from scipy.optimize import linear_sum_assignment  # type: ignore

                # Rank distance only — no hint, no centroid.
                cost2 = _compat.np.zeros(
                    (len(remaining_panels), len(remaining_segs)),
                    dtype=_compat.np.float64,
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
                    pad = _compat.np.full((side, side), 1e9, dtype=_compat.np.float64)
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

        for panel_i, seg_i in sorted(assignment.items()):
            sorted_r = sorted_results[panel_i]
            pid = sorted_r.get("panel_id")
            queue = orig_panel_positions.get(pid)
            if not queue:
                continue
            orig_i = queue.pop(0)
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
            if panel_i in ocr_paired:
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
        return results


    def _verify_panel_pairings(
        self, results: list[dict[str, Any]], paper_id: str
    ) -> list[dict[str, Any]]:
        """Read-back verification: OCR every panel crop and reconcile the
        printed number against the row's panel_id (v4 audit remediation).

        Per figure with ≥2 specimen rows:
          * crop OCR shows ≥2 alpha words and NO digit → the "panel" is a
            chart/map/legend fragment → species cleared +
            ``needs_review(non_micrograph_crop_readback)``;
          * crop OCR reads digit D:
              - D == panel_id → stamp ``association_method=
                "printed_number_ocr_readback"`` (positive confirmation);
              - D == another row's panel_id in the same figure → the two
                crops were swapped: exchange panel_path/bbox (crop follows
                the printed number, species stays with the caption) and
                stamp ``readback_swap``;
              - otherwise → ``needs_review(panel_label_mismatch)``.
          * distinct printed digits > rows → ``needs_review(panels_missing)``.

        Gated on ``extra["verify_panel_readback"]`` (default True); silent
        no-op when no OCR backend is available.
        """
        _cfg = getattr(self, "config", None)
        if _cfg is not None and not _cfg.extra.get("verify_panel_readback", True):
            return results
        ocr = getattr(self, "ocr", None)
        if ocr is None or not results:
            return results
        from ..preprocess import imread_unicode as _imread

        # 2026-09-17: the primary OCR backend on this class of machines
        # (PaddleOCR + onednn) silently returns [] — pass-0 already works
        # around it with an easyocr fallback; read-back needs the same.
        _fb = getattr(self, "_readback_ocr_fallback", None)
        if _fb is None:
            # 2026-12-20 live-test perf fix (Ito 2021 ~7 min in read-back):
            # when the primary backend IS easyocr, a second easyocr backend
            # is a duplicate subprocess/model load that returns the same
            # reading. Skip it.
            if str(getattr(ocr, "backend", "") or "").lower() == "easyocr":
                self._readback_ocr_fallback = False
                _fb = False
        if _fb is None:
            # 2026-09-17 (self-review): same double-init guard.
            with _compat.RadiolarianPipeline._PLATE_OCR_CACHE_LOCK:
                _fb = getattr(self, "_readback_ocr_fallback", None)
                if _fb is None:
                    try:
                        _fb = _compat.OCRBackend(
                            backend="easyocr",
                            use_gpu=self.config.use_gpu,
                            lang=self.config.extra.get("ocr_lang", "en"),
                            isolated=bool(self.config.extra.get("ocr_isolated", True)),
                            ocr_call_timeout_sec=int(
                                self.config.extra.get("ocr_call_timeout_sec", 120)
                            ),
                        )
                    except Exception:
                        _fb = False  # sentinel: unavailable
                    self._readback_ocr_fallback = _fb

        def _plate_tokens(plate_img, w_img, h_img):
            try:
                toks = ocr.recognize_panel(plate_img, (0, 0, int(w_img), int(h_img))) or []
            except Exception:
                toks = []
            if any(
                (getattr(t, "text", "") or "").strip().strip(".,;:()[]").isdigit() for t in toks
            ):
                return toks
            if _fb:
                try:
                    return _fb.recognize_panel(plate_img, (0, 0, int(w_img), int(h_img))) or []
                except Exception:
                    return []
            return toks

        def _crop_tokens(path: _compat.Path):
            # 2026-09-17 (self-review): bbox (0,0,0,0) made
            # recognize_panel_label's `x1 <= x0` guard return [] on every
            # call — the crop digit channel was dead. Pass the crop's real
            # dims so the whole crop is scanned for a printed label.
            try:
                _cimg = _imread(str(path))
                _cdims = (
                    (0, 0, int(_cimg.shape[1]), int(_cimg.shape[0]))
                    if _cimg is not None
                    else (0, 0, 0, 0)
                )
            except Exception:
                _cdims = (0, 0, 0, 0)
            try:
                toks = ocr.recognize_panel_label(_compat.Path(path), _cdims, label_corner="tl") or []
            except Exception:
                toks = []
            if toks:
                return toks
            if _fb:
                try:
                    return _fb.recognize_panel_label(_compat.Path(path), _cdims, label_corner="tl") or []
                except Exception:
                    return []
            return toks

        by_fig: dict[str, list[dict[str, Any]]] = {}
        for r in results:
            if (r.get("species") or "").strip() and r.get("panel_path"):
                by_fig.setdefault(str(r.get("figure_id")), []).append(r)

        for fig_id, rows in by_fig.items():
            if len(rows) < 2:
                continue
            # 2026-09-17 (self-review fix): printed figure numbers live on
            # the PLATE page, not inside the specimen crops (crops are the
            # specimen region only — OCR on them returns []). OCR the plate
            # image once and attribute digit positions to row bboxes.
            # 2026-09-17 (speed fix D): if pass-0 already OCR'd this plate,
            # reuse its tokens and skip the imread + full-plate OCR.
            cache_key = (paper_id, fig_id)
            entry = self._plate_ocr_tokens_cache_get_entry(cache_key)
            cached_tokens = entry.get("tokens") if entry else None
            # Task 4.2 (2026-12-19): pass-0 caches the plate ndarray next to
            # its tokens, so read-back reuses it instead of re-reading the
            # file when its token slot is empty.
            plate_img = entry.get("image") if entry else None
            if cached_tokens is None and plate_img is None:
                for r in rows:
                    md0 = r.get("metadata") or {}
                    pp = md0.get("figure_image_path") or md0.get("image_path")
                    if pp and _compat.Path(pp).exists():
                        plate_img = _imread(str(pp))
                        if plate_img is not None:
                            break
            if plate_img is None and cached_tokens is None:
                continue
            if cached_tokens is not None:
                tokens = cached_tokens
            else:
                h_img, w_img = plate_img.shape[:2]
                tokens = _plate_tokens(plate_img, w_img, h_img)
                self._plate_ocr_tokens_cache_put(
                    cache_key,
                    tokens,
                    image_hash=self._plate_ocr_image_hash(plate_img),
                    image=plate_img,
                )
            digit_pts: list[tuple[str, float, float]] = []
            word_pts: list[tuple[str, float, float]] = []
            for t in tokens:
                txt = (getattr(t, "text", "") or "").strip().strip(".,;:()[]")
                bb = getattr(t, "bbox", None)
                if not txt or not bb or len(bb) != 4:
                    continue
                cx, cy = bb[0] + bb[2] / 2.0, bb[1] + bb[3] / 2.0
                if txt.isdigit() and 0 < int(txt) <= 300:
                    digit_pts.append((txt, cx, cy))
                elif len(txt) >= 3 and txt.isalpha():
                    word_pts.append((txt.lower(), cx, cy))
            if not digit_pts:
                continue  # plate carries no readable printed numbers

            # per-row: digits whose centre falls inside the row's bbox
            reads: dict[int, tuple[str, list[str]]] = {}
            frag_rows: set[int] = set()
            for r in rows:
                bbox = r.get("bbox")
                words_j, digits, crop_digits = "", [], []
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    # 2026-10-21 (bug audit M1): row bboxes are in the
                    # CORNER form [x1, y1, x2, y2] — the dataset
                    # standard since the 2026-09-29 unification commit
                    # (association.py writes corners via
                    # _panel_bbox_corners; the phase67 segmentation
                    # recovery writes [x, y, x+w, y+h]).  This code
                    # unpacked them as [x, y, w, h] and computed the
                    # window as (x-25, y-25, x+w+25, y+h+25) — i.e.
                    # the RIGHT/BOTTOM edges were computed as x1+x2
                    # instead of x2, inflating the search window and
                    # letting neighbouring panels' printed numbers leak
                    # into this row's read-back.
                    window = _compat._bbox_read_window(bbox)
                    if window is not None:
                        x0, y0, x1, y1 = window
                        digits = [
                            txt for txt, cx, cy in digit_pts if x0 <= cx <= x1 and y0 <= cy <= y1
                        ]
                        words_j = " ".join(
                            txt for txt, cx, cy in word_pts if x0 <= cx <= x1 and y0 <= cy <= y1
                        )
                if r.get("panel_path") and _compat.Path(r["panel_path"]).exists():
                    ctoks = _crop_tokens(r["panel_path"])
                    for t in ctoks:
                        txt = (getattr(t, "text", "") or "").strip().strip(".,;:()[]")
                        if txt.isdigit():
                            crop_digits.append(txt)
                        elif len(txt) >= 3 and txt.isalpha():
                            words_j = (words_j + " " + txt.lower()).strip()
                reads[id(r)] = (words_j, digits, crop_digits)
                # chart/legend fragment: annotation words, no printed digit
                if not digits and not crop_digits and len(words_j.split()) >= 2:
                    frag_rows.add(id(r))

            row_by_panel: dict[str, dict[str, Any]] = {}
            for r in rows:
                p = str(r.get("panel_id") or "").strip()
                if p.isdigit() and p not in row_by_panel:
                    row_by_panel[p] = r
            claimed: set[str] = set()
            swapped: set[int] = set()
            for r in rows:
                md = r.setdefault("metadata", {})
                if id(r) in frag_rows:
                    md["needs_review"] = True
                    reasons = list(md.get("review_reasons") or [])
                    if "non_micrograph_crop_readback" not in reasons:
                        reasons.append("non_micrograph_crop_readback")
                    md["review_reasons"] = reasons
                    r["species"] = None
                    continue
                p = str(r.get("panel_id") or "").strip()
                words_j, digits, crop_digits = reads[id(r)]
                if not digits and not crop_digits:
                    continue
                if not p.isdigit():
                    continue
                d = digits[0] if digits else (crop_digits[0] if crop_digits else "")
                if not d:
                    continue
                claimed.add(d)
                if d == p:
                    md["association_method"] = "printed_number_ocr_readback"
                    continue
                other = row_by_panel.get(d)
                other_inside = reads[id(other)][1] if other else []
                if (
                    other is not None
                    and other is not r
                    and id(other) not in swapped
                    and str(other.get("panel_id")) != p
                    # classic transposition only: the other bbox claims OUR
                    # panel number and NOT its own — swapping otherwise
                    # corrupts rows the read-back already confirmed.
                    and other_inside
                    and d not in other_inside
                    and other_inside[0] == p
                ):
                    r["panel_path"], other["panel_path"] = (
                        other.get("panel_path"),
                        r.get("panel_path"),
                    )
                    r["bbox"], other["bbox"] = other.get("bbox"), r.get("bbox")
                    swapped.update({id(r), id(other)})
                    claimed.add(p)
                    for victim in (r, other):
                        mv = victim.setdefault("metadata", {})
                        mv["association_method"] = "readback_swap"
                else:
                    md["needs_review"] = True
                    reasons = list(md.get("review_reasons") or [])
                    if "panel_label_mismatch" not in reasons:
                        reasons.append("panel_label_mismatch")
                    md["review_reasons"] = reasons
            # coverage: printed digits on the plate that no row claims
            unclaimed = [txt for txt, _cx, _cy in digit_pts if txt not in claimed]
            if unclaimed:
                for r in rows:
                    md = r.setdefault("metadata", {})
                    md["needs_review"] = True
                    reasons = list(md.get("review_reasons") or [])
                    tag = f"panels_missing({len(rows)}/{len(digit_pts)})"
                    if tag not in reasons:
                        reasons.append(tag)
                    md["review_reasons"] = reasons
            _compat.logger.info(
                "readback %s/%s: %d rows, %d printed digits on plate, %d unclaimed, %d swaps",
                paper_id,
                fig_id,
                len(rows),
                len(digit_pts),
                len(unclaimed),
                len(swapped) // 2,
            )
        return results
