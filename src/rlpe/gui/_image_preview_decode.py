"""Private implementation helpers moved out of the public module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsRectItem


def _load_pixmap(self, path: Path) -> QPixmap | None:
    """Load image via cv2 (BGR → RGB) or PIL fallback.

    audit 2026-08-20 B-4: oversized SEM scans are downsampled to
    ``MAX_PREVIEW_LONG_EDGE`` before the QImage conversion so a
    single click can't OOM the GUI.

    audit 2026-10-22: the size limit used to be applied AFTER the
    full-resolution decode — a 10000x10000 plate allocated the
    300 MB BGR frame, then another 300 MB for the BGR → RGB copy
    and a third one for the downsample (peak ~600 MB, all on the
    GUI thread, which froze the window for seconds). The limit is
    now applied at DECODE time: the pixel size is read from the
    file header and the image is decoded straight into the
    reduced buffer, so the full-resolution frame is never copied
    around (and, for JPEG, never even decoded).
    """
    from .image_preview import LARGE_FILE_WARN_BYTES, MAX_PREVIEW_LONG_EDGE

    try:
        import cv2

        # File-size pre-check — purely informational, but a 200 MB+
        # image explains a multi-second freeze during load.
        try:
            size_bytes = path.stat().st_size
            if size_bytes > LARGE_FILE_WARN_BYTES:
                self._log.warning(
                    "Large image file %s (%.1f MB); load may be slow",
                    path,
                    size_bytes / (1024 * 1024),
                )
        except OSError:
            # stat() failure is non-fatal — imread below will report it
            pass

        # audit 2026-10-22: probe the pixel size from the file
        # HEADER (no pixel decode) so the limit can be applied
        # before the pixels are allocated.
        full_w, full_h = self._probe_image_size(path)
        max_w, max_h = self._preview_target_size(full_w, full_h)
        if full_w > 0 and full_h > 0 and (full_w > max_w or full_h > max_h):
            self._log.warning(
                "Image too large (%dx%d); decoding reduced to fit %d long edge",
                full_w,
                full_h,
                MAX_PREVIEW_LONG_EDGE,
            )
            arr = self._decode_reduced(path, max_w, max_h)
            if arr is not None:
                return self._array_to_pixmap(arr)
            # Reduced decoding unavailable → fall through to the
            # full decode + downsample path below.

        arr = self._decode_full(path)
        if arr is None:
            return None
        h, w = arr.shape[:2]
        # The header probe may have failed (unknown size) → derive
        # the limit from the decoded frame instead.
        tw, th = self._preview_target_size(w, h)
        if w > tw or h > th:
            scale = MAX_PREVIEW_LONG_EDGE / max(w, h)
            # INTER_AREA is the correct interpolation for downsampling
            # (it averages source pixels instead of point-sampling).
            arr = cv2.resize(
                arr,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            h, w = arr.shape[:2]
            self._log.warning("Downsampled preview to %dx%d", h, w)
        return self._array_to_pixmap(arr)
    except Exception as exc:
        self._log.warning("Failed to load image %s: %s", path, exc)
        return None


def _probe_image_size(path: Path) -> tuple[int, int]:
    """Read the pixel size from the file HEADER (no pixel decode).

    PIL only parses the header at this point, so the probe stays
    cheap even for a 300 MB SEM scan. Returns ``(0, 0)`` when the
    size cannot be determined (unknown format / PIL missing) —
    the caller then falls back to the plain full-size decode.
    """
    try:
        from PIL import Image as PILImage

        with PILImage.open(path) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:
        return 0, 0


def _decode_reduced(self, path: Path, max_w: int, max_h: int) -> np.ndarray | None:
    """Decode ``path`` straight into a reduced RGB buffer.

    OpenCV's ``IMREAD_REDUCED_*`` flags ask the decoder for a
    1/2, 1/4 or 1/8 scale image. For JPEG this is a real SCALED
    decode (libjpeg never materialises the full-size frame) and
    OpenCV applies the same reduction to PNG — so the full-size
    buffer is not copied around twice any more, which is what used
    to push the peak memory to 2-3x the image size on the GUI
    thread.

    Returns ``None`` when the reduced decode fails; the caller
    then falls back to the full decode + downsample path.
    """
    try:
        import cv2

        full_w, full_h = self._probe_image_size(path)
        flag = self._reduced_flag(full_w, full_h, max_w, max_h)
        arr = cv2.imread(str(path), flag)
        if arr is None:
            # cv2 cannot read this file → PIL (draft = scaled
            # JPEG decode, thumbnail = the downsample).
            from PIL import Image as PILImage

            with PILImage.open(path) as im:
                try:
                    im.draft("RGB", (max_w, max_h))
                except Exception:
                    pass  # not a JPEG — draft is a no-op
                im.thumbnail((max_w, max_h), PILImage.Resampling.LANCZOS)
                return np.array(im.convert("RGB"))
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        h, w = arr.shape[:2]
        if w >= max_w and h >= max_h:
            # The reduced frame still covers the preview box → snap
            # it to the box, which is exactly the size the old
            # (decode-then-resize) path produced.
            arr = cv2.resize(arr, (max_w, max_h), interpolation=cv2.INTER_AREA)
        elif w > max_w or h > max_h:
            scale = min(max_w / w, max_h / h)
            arr = cv2.resize(
                arr,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return arr
    except Exception as exc:
        self._log.warning("Reduced decode failed for %s: %s", path, exc)
        return None


def _decode_full(path: Path) -> np.ndarray | None:
    """Full-resolution decode (cv2 first, PIL fallback) → RGB array."""
    import cv2

    arr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if arr is None:
        # Fallback: try PIL
        from PIL import Image as PILImage

        with PILImage.open(path) as im:
            # GUI-BUG-M1 fix: copy BEFORE passing to QImage — PIL's
            # with-block may close the image buffer before QImage
            # uses the array if we pass the array directly.
            arr = np.array(im.convert("RGB")).copy()
    else:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr


def _array_to_pixmap(arr: np.ndarray) -> QPixmap:
    """RGB numpy array → QPixmap."""
    h, w = arr.shape[:2]
    # Phase 56 audit: copy the numpy array first so QImage owns its buffer.
    arr = np.ascontiguousarray(arr)
    # PySide6 has no numpy-buffer overload for the QImage constructor.
    qimg = QImage(arr, w, h, w * 3, QImage.Format_RGB888)  # type: ignore[call-overload]
    return QPixmap.fromImage(qimg)


def _overlay_bboxes(self) -> None:
    """Draw bounding boxes as QGraphicsRectItem overlays."""
    from .image_preview import BBOX_PALETTE, _bbox_tooltip

    # Phase 41: remove any existing bbox items first so successive
    # set_bboxes / set_image calls don't pile up overlays.
    for item in self._bbox_items:
        try:
            self._scene.removeItem(item)
        except RuntimeError:
            # Item may have been deleted by Qt already
            pass
    self._bbox_items.clear()
    # Phase 44: also remove QGraphicsTextItem labels. Previously
    # these leaked across set_image() / set_bboxes() calls
    # because the text items weren't tracked in _bbox_items
    # (they're a different Qt class). Result: species name
    # labels piled up at the top-left of the preview.
    for item in self._text_items:
        try:
            self._scene.removeItem(item)
        except RuntimeError:
            pass
    self._text_items.clear()

    if not self._current_path or not self._bboxes:
        return
    # Ensure scene still has the pixmap item
    items = self._scene.items()
    if not items:
        return
    # Colours cycle through the bbox palette (see BBOX_PALETTE).
    palette = list(BBOX_PALETTE)
    font = QFont()
    font.setPointSize(10)
    font.setBold(True)
    # audit 2026-07-31: guard against coordinate-space mismatch.
    # Rows carry PAGE-level bboxes; if the loaded image is a panel
    # crop (no figure image available), the rects land far outside
    # the image. Skip rects that start beyond the image bounds.
    img_w = self._pixmap.width() if self._pixmap is not None else 0
    img_h = self._pixmap.height() if self._pixmap is not None else 0
    for i, bbox in enumerate(self._bboxes):
        coords = bbox.get("bbox") or bbox.get("bounding_box")
        if not coords or len(coords) != 4:
            continue
        # 2026-10-24 (frontend audit F2): the dataset standard is
        # CORNER form [x1, y1, x2, y2] — ``pipeline.normalize_bbox``
        # has emitted it since F4, the schema (PanelRecord.bbox /
        # FigureRecord.bbox) declares it, and every MatchResult row
        # carries metadata["bbox_semantics"] = "corners". The old
        # ``x, y, w, h = coords`` unpack read the second corner as a
        # WIDTH/HEIGHT, so every overlay rect was drawn at (x1, y1)
        # with size (x2, y2) — misplaced and oversized on the exact
        # view (Results → image preview) a scientist uses to verify
        # the extraction.
        x1, y1, x2, y2 = coords
        w = max(0.0, float(x2) - float(x1))
        h = max(0.0, float(y2) - float(y1))
        if img_w > 0 and img_h > 0 and (x1 >= img_w or y1 >= img_h):
            continue
        colour = palette[i % len(palette)]
        pen = QPen(colour, 3)
        rect_item = QGraphicsRectItem(x1, y1, w, h)
        rect_item.setPen(pen)
        # Phase F-3 NIT: build the fill QColor by copying the
        # stroke colour and setting alpha — cheaper and clearer
        # than re-passing red/green/blue to a fresh QColor.
        fill_colour = QColor(colour)
        fill_colour.setAlpha(32)
        rect_item.setBrush(QBrush(fill_colour))
        rect_item.setData(0, bbox)
        rect_item.setToolTip(_bbox_tooltip(bbox))
        self._scene.addItem(rect_item)
        self._bbox_items.append(rect_item)
        # Label with species name (if any)
        species = bbox.get("species") or bbox.get("label_text") or ""
        confidence = bbox.get("confidence")
        label_text = species[:30] if species else f"#{i + 1}"
        if isinstance(confidence, (int, float)):
            label_text = f"{label_text}  ({confidence:.2f})"
        text_item = self._scene.addText(label_text, font)
        text_item.setDefaultTextColor(colour)
        text_item.setPos(x1 + 4, y1 + 4)
        text_item.setData(0, bbox)
        text_item.setToolTip(_bbox_tooltip(bbox))
        # Phase 44: track the text item so _overlay_bboxes can
        # remove it on the next set_bboxes / set_image call.
        self._text_items.append(text_item)
