from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _compat


class DetectionVerifyMixin:
    if TYPE_CHECKING:
        _plate_ocr_image_hash: Any
        _plate_ocr_tokens_cache_get_entry: Any
        _plate_ocr_tokens_cache_put: Any
        config: Any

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

        def _crop_tokens(path: Path):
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
                toks = ocr.recognize_panel_label(Path(path), _cdims, label_corner="tl") or []
            except Exception:
                toks = []
            if toks:
                return toks
            if _fb:
                try:
                    return _fb.recognize_panel_label(Path(path), _cdims, label_corner="tl") or []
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
                    if pp and Path(pp).exists():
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
            digit_boxes: dict[str, list[tuple[float, float, int, int, int, int]]] = {}
            for t in tokens:
                txt = (getattr(t, "text", "") or "").strip().strip(".,;:()[]")
                bb = getattr(t, "bbox", None)
                if not txt or not bb or len(bb) != 4:
                    continue
                cx, cy = bb[0] + bb[2] / 2.0, bb[1] + bb[3] / 2.0
                if txt.isdigit() and 0 < int(txt) <= 300:
                    digit_pts.append((txt, cx, cy))
                    digit_boxes.setdefault(txt, []).append(
                        (cx, cy, int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3]))
                    )
                elif len(txt) >= 3 and txt.isalpha():
                    word_pts.append((txt.lower(), cx, cy))
            if not digit_pts:
                continue  # plate carries no readable printed numbers

            # per-row: digits whose centre falls inside the row's bbox
            reads: dict[int, tuple[str, list[str], list[str]]] = {}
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
                if r.get("panel_path") and Path(r["panel_path"]).exists():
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
            plate_pil = None
            if plate_img is not None:
                try:
                    from PIL import Image as _PILImage

                    _arr = plate_img[:, :, ::-1] if plate_img.ndim == 3 else plate_img
                    plate_pil = _PILImage.fromarray(_arr)
                    _plate_h, _plate_w = _arr.shape[:2]
                except Exception:
                    plate_pil = None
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
                    # Dense plates (many small panels): the box may sit on a
                    # neighbouring printed number.  Anchor the box to the
                    # OCR-read position of this row's OWN printed number by
                    # shifting it minimally (same size) so the crop again
                    # carries its own label.
                    _anchored = False
                    _anchor = next(iter(digit_boxes.get(p) or []), None)
                    if (
                        _anchor is not None
                        and plate_pil is not None
                        and isinstance(r.get("bbox"), (list, tuple))
                        and len(r["bbox"]) == 4
                    ):
                        _acx, _acy, _tx, _ty, _tw, _th = _anchor
                        _x1, _y1, _x2, _y2 = (float(v) for v in r["bbox"])
                        _bw, _bh = _x2 - _x1, _y2 - _y1
                        if _bw > 0 and _bh > 0 and not (
                            _x1 <= _acx <= _x2 and _y1 <= _acy <= _y2
                        ):
                            _pad = 8
                            _nx1, _ny1, _nx2, _ny2 = _x1, _y1, _x2, _y2
                            if _acx < _x1:
                                _nx1, _nx2 = _tx - _pad, _tx - _pad + _bw
                            elif _acx > _x2:
                                _nx2, _nx1 = _tx + _tw + _pad, _tx + _tw + _pad - _bw
                            if _acy < _y1:
                                _ny1, _ny2 = _ty - _pad, _ty - _pad + _bh
                            elif _acy > _y2:
                                _ny2, _ny1 = _ty + _th + _pad, _ty + _th + _pad - _bh
                            if _nx1 < 0:
                                _nx2 -= _nx1
                                _nx1 = 0
                            if _nx2 > _plate_w:
                                _nx1 -= _nx2 - _plate_w
                                _nx2 = _plate_w
                            if _ny1 < 0:
                                _ny2 -= _ny1
                                _ny1 = 0
                            if _ny2 > _plate_h:
                                _ny1 -= _ny2 - _plate_h
                                _ny2 = _plate_h
                            _nx1, _ny1 = max(0, int(_nx1)), max(0, int(_ny1))
                            _nx2, _ny2 = min(_plate_w, int(_nx2)), min(_plate_h, int(_ny2))
                            if _nx2 - _nx1 >= 4 and _ny2 - _ny1 >= 4:
                                r["bbox"] = [_nx1, _ny1, _nx2, _ny2]
                                ppath = r.get("panel_path")
                                if ppath:
                                    try:
                                        crop = plate_pil.crop((_nx1, _ny1, _nx2, _ny2))
                                        Path(ppath).parent.mkdir(parents=True, exist_ok=True)
                                        crop.save(str(ppath), "PNG")
                                    except Exception:
                                        _compat.logger.debug(
                                            "printed-number anchor crop rewrite failed",
                                            exc_info=True,
                                        )
                                md["association_method"] = "printed_number_ocr_anchor"
                                md["printed_panel_id"] = p
                                claimed.add(p)
                                _prev = reads.get(id(r), ("", [], []))
                                reads[id(r)] = (_prev[0], [p, *_prev[1]], _prev[2])
                                _anchored = True
                    if _anchored:
                        continue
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
