from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from . import _compat


class DetectionOcrMixin:
    if TYPE_CHECKING:
        _pass0_diag_by_fig: Any
        config: Any

    @staticmethod
    def _plate_ocr_image_hash(image: np.ndarray) -> str:
        """Content fingerprint used to reject stale plate-OCR cache hits."""
        import hashlib

        # 2026-12-14 (pipeline_a P2-6): ``ascontiguousarray(image).tobytes()``
        # copied the WHOLE plate (~36 MB for 4000x3000x3) on every call, on top
        # of the array the caller already holds. The digest only has to reject a
        # stale cache entry for the same (paper_id, figure_id), so a strided
        # subsample plus the shape/dtype is both sufficient and ~50x cheaper.
        # The stride is fixed, so the same array always hashes the same way.
        sampled = np.ascontiguousarray(image[::7, ::7])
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
        self._pass0_diag_by_fig[_diag_key] = {
            "digit_tokens": False,
            "read_failed": False,
            "labels": [],
        }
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
                _crashes_before = int(getattr(ocr, "crash_count", 0) or 0)
                tokens = ocr.recognize_panel(region_img, (0, 0, int(w_img), int(h_img)))
                digit_tokens_seen = _has_digit_tokens(tokens)
                if int(getattr(ocr, "crash_count", 0) or 0) > _crashes_before and not tokens:
                    pass0_diag["read_failed"] = True
                    return assignments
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
                    _fb_crashes_before = int(getattr(fb, "crash_count", 0) or 0)
                    tokens = fb.recognize_panel(region_img, (0, 0, int(w_img), int(h_img)))
                    digit_tokens_seen = _has_digit_tokens(tokens)
                    if int(getattr(fb, "crash_count", 0) or 0) > _fb_crashes_before and not tokens:
                        pass0_diag["read_failed"] = True
                        return assignments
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
                pass0_diag["read_failed"] = True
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

        # Keep every clean printed-number read. Discarding partial evidence
        # forces the caller into rank pairing, which is unsafe on jittered
        # grids and was the direct cause of swapped panel crops.
        pass0_diag["digit_tokens"] = digit_tokens_seen or bool(assignments)
        pass0_diag["assignments"] = len(assignments)
        pass0_diag["labels"] = sorted(assignments)
        if len(assignments) < len(wanted_labels):
            _compat.logger.debug(
                "printed-number pass: paired %d/%d labels; unmatched labels "
                "will remain review-required instead of rank-paired",
                len(assignments),
                len(wanted_labels),
            )
        return assignments
