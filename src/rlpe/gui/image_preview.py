"""Image preview widget — QGraphicsView with zoom/pan + bbox overlay.

Designed for radiolarian plate images:
* Loads PNG / JPG via cv2 + numpy → QPixmap
* Renders detected panel bounding boxes as QGraphicsRectItem overlays
* Mouse wheel = zoom (anchored at cursor)
* Drag = pan
* Double-click = fit to window
* Crosshair cursor when "measure" tool is active (Phase 33+)

This is the single most complex widget in the GUI. It is also
the one most likely to need iteration — keep the interface small
(zoom/pan/fit only for now) and add tools (measure, annotate,
delete bbox) in Phase 33+.
"""

from __future__ import annotations

import weakref
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsTextItem,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import i18n
from .constants import BUTTON_MIN_WIDTH, IMAGE_PREVIEW_MIN_SIZE
from .styles import SPACE_S
from .utils import get_gui_logger

# ============================================================
# Memory guards (audit 2026-08-20 B-4 / M-20)
# ============================================================
# A raw SEM plate scan can be 10000x10000 RGB — 300 MB as a numpy
# array, another 300 MB as a QImage, plus the cv2.imread intermediate.
# Clicking one such image in the results table used to OOM the GUI.
# We downsample anything above MAX_IMAGE_PIXELS to MAX_PREVIEW_LONG_EDGE
# before handing it to Qt; the preview is display-only so the loss of
# resolution is not user-visible at typical zoom levels.
MAX_IMAGE_PIXELS = 50_000_000  # ~50 megapixels (e.g. 7000x7000 RGB ~ 147MB)
MAX_PREVIEW_LONG_EDGE = 4096  # downsample to this for in-memory preview

# Phase F-3 MINOR: extracted magic 1.15 as a named constant.
# 1.15 ≈ 2^(1/6) — the same factor Microsoft Photo Viewer uses for
# mouse-wheel zoom; one notch ≈ +15% which is the sweet spot between
# fine control and rapid traversal.
ZOOM_WHEEL_FACTOR = 1.15

# Phase F-3 MINOR: bbox palette lifted from an inline list literal to
# a module-level tuple. matplotlib's tab10 first 5 entries (blue /
# green / red / purple / orange) — visually distinct on both light
# and dark themes and colour-blind safe for the common deuteranopia /
# protanopia profiles.
BBOX_PALETTE: tuple[QColor, ...] = (
    QColor("#1f77b4"),  # blue
    QColor("#2ca02c"),  # green
    QColor("#d62728"),  # red
    QColor("#9467bd"),  # purple
    QColor("#ff7f0e"),  # orange
)
# Pure warning threshold — we still have to open the file, but a
# 200 MB+ image is worth a log line so a slow/heavy load is explainable.
LARGE_FILE_WARN_BYTES = 200 * 1024 * 1024


# ============================================================
# Language switching
# ============================================================
# The toolbar path label and the hint bar both carry the objectName
# "metricLabel" (the QSS id selector) — and that name is shared by
# FOUR other widgets in the GUI (the jobs-tab summary, the results
# status line and the main window's version label). The i18n registry
# is keyed by objectName and applies a key to EVERY widget with that
# name, so registering the preview labels would overwrite the other
# four on every language switch, while a unique objectName would drop
# the "QLabel#metricLabel" styling (styles.py is owned elsewhere).
# The preview therefore re-texts itself through its own i18n listener.
#
# The widgets are held in a WeakSet: PySide6 6.11 does not deliver the
# ``destroyed`` signal to Python slots, so a per-instance listener
# could not be removed again and would keep the widget alive.
_PREVIEW_WIDGETS: weakref.WeakSet[ImagePreviewWidget] = weakref.WeakSet()


def _preview_language_listener(lang: str) -> None:
    """Re-text every live preview widget when the language changes."""
    for widget in list(_PREVIEW_WIDGETS):
        try:
            widget._on_language_changed(lang)
        except RuntimeError:
            # The widget is being destroyed — nothing to re-text.
            pass


i18n.add_listener(_preview_language_listener)


# ============================================================
# Image preview widget
# ============================================================
class ImagePreviewWidget(QWidget):
    """Single-image preview with bbox overlay + zoom/pan controls."""

    bbox_clicked = Signal(dict)  # the bbox dict that was clicked

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._log = get_gui_logger()
        self._current_path: Path | None = None
        self._bboxes: list[dict[str, Any]] = []
        # Phase 41: track QGraphicsRectItem references for bbox
        # overlays so we can remove them on set_image() and avoid
        # the leak where old bboxes pile up across image swaps.
        self._bbox_items: list[QGraphicsRectItem] = []
        # Phase 44: also track QGraphicsTextItem labels (species
        # name + confidence). Without this, text labels pile up
        # across set_image() / set_bboxes() calls because the
        # text items aren't QGraphicsRectItem and were never
        # removed in _overlay_bboxes().
        self._text_items: list[QGraphicsTextItem] = []
        self._zoom: float = 1.0
        # audit 2026-08-01 W1 (C1): _overlay_bboxes reads this to skip
        # bboxes outside the image bounds. Initialized so attribute
        # access in __init__/early-returns is safe.
        self._pixmap: QPixmap | None = None
        # audit 2026-10-22: the toolbar path label has three states
        # ("no image" / "missing" / "failed") plus the raw image path.
        # The state is remembered as (i18n_key, name_arg, tooltip) so a
        # language switch can re-render it in the new language.
        self._path_label_state: tuple[str, str, str] = ("preview.no_image", "", "")
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Toolbar (small)
        bar = QHBoxLayout()
        bar.setContentsMargins(SPACE_S, SPACE_S, SPACE_S, 0)
        bar.setSpacing(SPACE_S)

        # audit 2026-10-22: the path label used to be registered with
        # ``tr_label(..., object_name="preview.path_label")`` and then
        # immediately re-named to "metricLabel" (for the QSS) — the
        # i18n registry is keyed by objectName, so the entry was
        # pruned on the next ``set_language()`` and the label kept
        # the old language forever. The registry cannot be used here
        # either: "metricLabel" is shared by FIVE widgets across the
        # GUI (this label, the hint bar, the jobs-tab summary, the
        # results status line and the main window's version label), so
        # registering under that name would overwrite their text on
        # every language switch. Both labels are therefore re-texted
        # by the widget's own i18n listener (see _on_language_changed).
        self._path_label = QLabel()
        self._path_label.setObjectName("metricLabel")
        # Audit 2026-09-05 (results-tab splitter collapse): cap the
        # label's minimum width. An explicit minimum overrides the
        # QLabel minimumSizeHint (the full text width when word wrap is
        # off), so a long image path can no longer raise this widget's
        # minimum width and invalidate the results tab's horizontal
        # QSplitter geometry. See :meth:`_set_path_label_text` for the
        # full incident notes and the regression test
        # tests/test_gui_path_label_splitter_2026_09_05.py.
        self._path_label.setMinimumWidth(1)
        bar.addWidget(self._path_label, 1)

        # Phase 37 audit fix: use i18n keys for the toolbar buttons so
        # the labels translate on language switch. (Emoji characters
        # have inconsistent width on offscreen renderers, so we set
        # an explicit max width to keep the toolbar from reflowing.)
        from .i18n_widgets import tr_button

        for key, slot in (
            ("preview.zoom_in", self._zoom_in),
            ("preview.zoom_out", self._zoom_out),
            ("preview.fit", self._fit_window),
            ("preview.actual", self._zoom_actual),
        ):
            btn = tr_button(key)
            btn.setMaximumWidth(BUTTON_MIN_WIDTH + 30)  # emoji + cn label
            btn.clicked.connect(slot)
            bar.addWidget(btn)

        outer.addLayout(bar)

        # Graphics view
        self._scene = QGraphicsScene(self)
        self._view = _PreviewGraphicsView(self._scene, self)
        self._view.setRenderHint(QPainter.Antialiasing)
        self._view.setRenderHint(QPainter.SmoothPixmapTransform)
        self._view.setBackgroundBrush(QBrush(QColor("#1f2937")))
        self._view.setMinimumSize(*IMAGE_PREVIEW_MIN_SIZE)
        # Phase 64: cap the preview width so the SEM image doesn't
        # dominate the bottom pane on widescreen displays. The
        # QGraphicsView still scales via Qt.KeepAspectRatio so the
        # image stays crisp at any width up to the cap.
        self._view.setMaximumWidth(IMAGE_PREVIEW_MIN_SIZE[0] * 2)
        self._view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        outer.addWidget(self._view, 1)

        # Hint bar
        # Phase 54 audit m4: hint was hardcoded English. Wrap with
        # i18n._tr("preview.hint") so the label translates on
        # language switch.
        # audit 2026-10-22: the hint was a BARE QLabel — it was never
        # registered with the i18n registry, so it never re-translated.
        # It is now re-texted by the widget's i18n listener (the
        # "metricLabel" objectName is shared app-wide and must not be
        # used as an i18n registry key).
        self._hint = QLabel()
        self._hint.setObjectName("metricLabel")
        self._hint.setAlignment(Qt.AlignCenter)
        outer.addWidget(self._hint)

        # Initial texts + language-switch subscription.
        self._hint.setText(i18n._tr("preview.hint"))
        self._render_path_label()
        _PREVIEW_WIDGETS.add(self)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def _set_path_label_state(self, key: str, name: str = "", tooltip: str = "") -> None:
        """Remember + render the toolbar path label's state.

        ``key`` is an i18n key ("preview.no_image" / "preview.missing"
        / "preview.failed") or "" for the plain image path (paths are
        data, not chrome, and are never translated). The state is
        remembered so a language switch can re-render the label.
        """
        self._path_label_state = (key, name, tooltip)
        self._render_path_label()

    def _render_path_label(self) -> None:
        """Render the remembered path-label state in the current language."""
        key, name, tooltip = self._path_label_state
        if key:
            text = i18n._tr(key).format(name=name) if name else i18n._tr(key)
        else:
            text = name
        self._set_path_label_text(text, tooltip=tooltip)

    def _on_language_changed(self, _lang: str) -> None:
        """Re-translate the path label + the hint bar.

        audit 2026-10-22: the i18n registry is keyed by objectName and
        both labels carry the shared "metricLabel" objectName (the QSS
        id selector), so they cannot be registered there — the module
        level listener (see ``_preview_language_listener``) is what
        makes them follow the language.
        """
        try:
            self._hint.setText(i18n._tr("preview.hint"))
            self._render_path_label()
        except RuntimeError:
            # The widget is being destroyed — nothing to re-text.
            pass

    def _set_path_label_text(self, text: str, tooltip: str | None = None) -> None:
        """Set the toolbar path label with eliding + a tooltip.

        Audit 2026-09-05 (results-tab splitter collapse): the label
        previously received the FULL image path via ``setText``. With
        word wrap off, ``QLabel.minimumSizeHint()`` equals the full
        text width, so a long output path silently raised the whole
        :class:`ImagePreviewWidget` minimum width to that pixel width
        (reproduced at 945 px). The results tab's horizontal splitter
        then held an invalid layout, and the FIRST user interaction
        with the divider handle — even a bare click — snapped the
        divider to the far left, pinning the detail pane at its 500 px
        minimum or pushing it out of the window on narrower displays
        ("右侧的数据直接消失"). The explicit ``setMinimumWidth(1)`` in
        :meth:`_build_ui` decouples the layout constraint from the
        text; this helper additionally elides the display text and
        keeps the full string reachable as a tooltip.
        """
        if tooltip is None:
            tooltip = text
        metrics = self._path_label.fontMetrics()
        elided = metrics.elidedText(text, Qt.ElideMiddle, max(self._path_label.width(), 120))
        self._path_label.setText(elided)
        self._path_label.setToolTip(tooltip)

    def set_image(self, image_path: Path | str | None) -> None:
        """Load an image from disk and display it."""
        if image_path is None:
            self._current_path = None
            # audit 2026-08-01 W1 (C1): clear self._pixmap so the
            # bounds-skip guard at line 274 reads (0, 0) and silently
            # skips the off-image bbox filter — i.e. behaves like the
            # pre-fix guard intentionally did for the "no image" case.
            self._pixmap = None
            self._scene.clear()
            # audit 2026-10-22: the scene rect must be reset too —
            # otherwise _fit_window / double-click still fits to the
            # PREVIOUS image's bounds (same reason clear() does it).
            self._scene.setSceneRect(QRectF())
            self._bbox_items.clear()  # Phase 41: clear bbox items too
            self._text_items.clear()  # Phase 55: also clear text items (bugfix)
            self._set_path_label_state("preview.no_image")
            return
        path = Path(image_path)
        self._current_path = path
        if not path.exists():
            self._pixmap = None
            self._scene.clear()
            # audit 2026-10-22: reset the scene rect on the failure
            # paths as well — the old bounds stayed in the scene and
            # "fit" / double-click fitted to the previous image.
            self._scene.setSceneRect(QRectF())
            self._bbox_items.clear()  # Phase 41: clear bbox items too
            self._text_items.clear()  # Phase 55: also clear text items (bugfix)
            self._set_path_label_state("preview.missing", path.name, str(path))
            return
        pix = self._load_pixmap(path)
        if pix is None:
            self._pixmap = None
            self._scene.clear()
            # audit 2026-10-22: same scene-rect reset as above.
            self._scene.setSceneRect(QRectF())
            self._bbox_items.clear()  # Phase 41: clear bbox items too
            self._text_items.clear()  # Phase 55: also clear text items (bugfix)
            self._set_path_label_state("preview.failed", path.name, str(path))
            return
        # audit 2026-08-01 W1 (C1): _overlay_bboxes reads self._pixmap
        # to detect off-image bboxes; before this fix the field was
        # never assigned so the guard silently treated img_w=img_h=0
        # and the bounds-skip never fired.
        self._pixmap = pix
        self._scene.clear()
        # Phase 41: also clear our explicit bbox item list so old
        # overlays don't survive a set_image() call.
        # Phase 55: also clear text items so species labels don't accumulate.
        self._bbox_items.clear()
        self._text_items.clear()
        item = QGraphicsPixmapItem(pix)
        self._scene.addItem(item)
        self._scene.setSceneRect(QRectF(pix.rect()))
        # Reset zoom and fit
        self._zoom = 1.0
        self._set_path_label_state("", str(path), str(path))
        self._view.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
        # Re-overlay bboxes
        self._overlay_bboxes()

    def set_bboxes(self, bboxes: list[dict[str, Any]]) -> None:
        """Replace the list of bbox overlays.

        Each bbox is a dict with keys:
          - bbox: (x1, y1, x2, y2) CORNER coordinates in image pixels
            (the dataset standard since F4 — see
            ``pipeline.normalize_bbox`` and the PanelRecord.bbox schema
            description). The overlay derives width/height internally.
          - species: optional str label
          - confidence: optional float
        """
        self._bboxes = list(bboxes)
        self._overlay_bboxes()

    def clear(self) -> None:
        # audit 2026-08-20 B-4: drop the QPixmap reference FIRST. The
        # old code only cleared the scene, so a 300 MB SEM pixmap
        # stayed alive in ``self._pixmap`` (and the path in
        # ``self._current_path``) long after the user cleared the
        # preview — clear() looked like it freed memory but did not.
        self._pixmap = None
        self._current_path = None
        # Phase 54 audit llm: also drop the tracked QGraphicsRectItem
        # and QGraphicsTextItem references. The old code only called
        # ``self._scene.clear()`` (which detaches them from the scene
        # but keeps the Python refs), so the next ``_overlay_bboxes``
        # call would ``try/except RuntimeError``-swallow stale items
        # and the user-visible overlays would briefly pile up.
        for item in (*self._bbox_items, *self._text_items):
            try:
                self._scene.removeItem(item)
            except RuntimeError:
                # Item may have been deleted by Qt already
                pass
        self._bbox_items.clear()
        self._text_items.clear()
        self._scene.clear()
        # Reset the scene rect too, otherwise _fit_window / double-click
        # still fits to the *old* image's bounds after a clear().
        self._scene.setSceneRect(QRectF())
        self._bboxes = []
        # audit 2026-08-20 B-4: reset the view's drag state to a known
        # good baseline. If clear() lands mid-drag (e.g. the job
        # finishes while the user is panning) the view would otherwise
        # keep _drag_mode=True and a closed-hand cursor forever.
        self._view._drag_mode = False
        self._view._drag_start = None
        self._view.setCursor(Qt.ArrowCursor)
        # audit 2026-10-22: this used to call ``setText`` directly and
        # bypassed ``_set_path_label_text`` — the tooltip of the
        # PREVIOUS image (its full path) stayed on the label while the
        # text already showed the no-image placeholder. Going through
        # the state helper resets the tooltip as well.
        self._set_path_label_state("preview.no_image")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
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

    @staticmethod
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

    @staticmethod
    def _preview_target_size(w: int, h: int) -> tuple[int, int]:
        """The box an image of ``w`` x ``h`` is allowed to occupy.

        Same rule as the old post-decode downsample: anything above
        ``MAX_IMAGE_PIXELS`` is scaled down so that its long edge
        becomes ``MAX_PREVIEW_LONG_EDGE``.
        """
        if w <= 0 or h <= 0:
            return w, h
        if w * h <= MAX_IMAGE_PIXELS:
            return w, h
        scale = MAX_PREVIEW_LONG_EDGE / max(w, h)
        return max(1, int(w * scale)), max(1, int(h * scale))

    @staticmethod
    def _reduced_flag(src_w: int, src_h: int, max_w: int, max_h: int) -> int:
        """Pick the OpenCV reduced-decode flag (1/2, 1/4 or 1/8 scale).

        The rule: use the SMALLEST reduced frame that still covers the
        preview box, so the preview keeps the same resolution as the
        old (decode-then-resize) result while the decoder allocates as
        little as possible. When even the 1/8 frame is smaller than
        the box the 1/2 frame is used and NOT upscaled — the preview
        is then slightly smaller than before, never larger.
        """
        import cv2

        for flag, divisor in (
            (cv2.IMREAD_REDUCED_COLOR_8, 8),
            (cv2.IMREAD_REDUCED_COLOR_4, 4),
            (cv2.IMREAD_REDUCED_COLOR_2, 2),
        ):
            if -(-src_w // divisor) >= max_w and -(-src_h // divisor) >= max_h:
                return flag
        # No reduced frame covers the box → take the largest one and
        # let the caller skip the (up-)scaling.
        return cv2.IMREAD_REDUCED_COLOR_2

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

    @staticmethod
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

    @staticmethod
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

    # ------------------------------------------------------------------
    # Toolbar slots
    # ------------------------------------------------------------------
    def _zoom_in(self) -> None:
        self._view.zoom_by(1.25, anchor_view_center=True)

    def _zoom_out(self) -> None:
        self._view.zoom_by(1 / 1.25, anchor_view_center=True)

    def _fit_window(self) -> None:
        if self._scene.sceneRect().isEmpty():
            return
        self._view.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
        self._zoom = 1.0

    def _zoom_actual(self) -> None:
        if self._scene.sceneRect().isEmpty():
            return
        self._view.resetTransform()
        self._zoom = 1.0


# ============================================================
# Internal graphics view with wheel-zoom + drag-pan
# ============================================================
class _PreviewGraphicsView(QGraphicsView):
    """QGraphicsView subclass with the preview UX conventions."""

    ZOOM_MIN = 0.05
    ZOOM_MAX = 25.0

    def __init__(self, scene: QGraphicsScene, parent: QWidget | None = None) -> None:
        super().__init__(scene, parent)
        self._drag_mode = False
        self._drag_start = None  # audit 2026-08-20 B-4: known-good baseline
        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setRenderHints(self.renderHints())

    # ------------------------------------------------------------------
    # Zoom + pan
    # ------------------------------------------------------------------
    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        """Wheel = zoom (ZOOM_WHEEL_FACTOR per notch, anchored at cursor)."""
        # AngleDelta is the standard wheel event payload
        delta = event.angleDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return
        factor = ZOOM_WHEEL_FACTOR if delta > 0 else 1 / ZOOM_WHEEL_FACTOR
        self.zoom_by(factor)
        # Phase 44: accept the event so it doesn't propagate to
        # the parent QScrollArea (which would scroll the panel
        # while the user is trying to zoom the image).
        event.accept()

    def zoom_by(self, factor: float, anchor_view_center: bool = False) -> None:
        if anchor_view_center:
            # Save current centre
            centre_scene = self.mapToScene(self.viewport().rect().center())
            self.scale(factor, factor)
            # Re-centre
            self.centerOn(centre_scene)
        else:
            self.scale(factor, factor)
        # Phase 42: clamp zoom WITHOUT resetting the transform.
        # The old code did ``self.resetTransform()`` when the
        # accumulated zoom exceeded ZOOM_MAX / ZOOM_MIN, which threw
        # away the pan offset and reset the centre to the origin.
        # Fixed: scale incrementally UP to the limit, not from
        # the original baseline. After this, the accumulated scale
        # is at most ZOOM_MAX / ZOOM_MIN but the pan offset is
        # preserved.
        current = self.transform().m11()
        if current > self.ZOOM_MAX:
            # We overshot ZOOM_MAX. Compute the inverse-scale factor
            # needed to bring us back to ZOOM_MAX, and apply it
            # relative to the current scale (not via resetTransform).
            correction = self.ZOOM_MAX / current
            self.scale(correction, correction)
        elif current < self.ZOOM_MIN:
            correction = self.ZOOM_MIN / current
            self.scale(correction, correction)

    # ------------------------------------------------------------------
    # Drag-pan with middle / right mouse button
    # ------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._drag_mode = True
            self._drag_start = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        # Bbox click on left-button → emit signal
        if event.button() == Qt.LeftButton and self.scene():
            scene_pos = self.mapToScene(event.pos())
            # Phase 55 audit F-8 — when bboxes overlap, Qt's
            # ``scene.items(pos)`` returns items in stacking order
            # (most-recently-added last). Because the label
            # (QGraphicsTextItem) is added AFTER the rect it sits
            # on top, the user clicking a label belonging to bbox
            # #1 could land on bbox #2's label if the labels
            # visually overlap. We prefer rect hits and only fall
            # back to labels if no rect was directly under the
            # cursor, matching the user's spatial expectation.
            items = self.scene().items(scene_pos)
            # Pass 1: try the rect first (the more "solid" target).
            for item in items:
                if isinstance(item, QGraphicsRectItem):
                    bbox_data = item.data(0)
                    if bbox_data:
                        _emit_bbox_clicked(self, bbox_data)
                        return
            # Pass 2: fall back to labels so a click on a species
            # name that has no rect underneath still works.
            for item in items:
                if isinstance(item, QGraphicsTextItem):
                    bbox_data = item.data(0)
                    if bbox_data:
                        _emit_bbox_clicked(self, bbox_data)
                        return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_mode:
            delta = event.pos() - self._drag_start
            self._drag_start = event.pos()
            hbar = self.horizontalScrollBar()
            vbar = self.verticalScrollBar()
            hbar.setValue(hbar.value() - delta.x())
            vbar.setValue(vbar.value() - delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_mode and event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._drag_mode = False
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        """Double-click anywhere → fit image to window."""
        if self.scene() and not self.scene().sceneRect().isEmpty():
            self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


# ============================================================
# Helpers
# ============================================================
def _emit_bbox_clicked(view: QGraphicsView, bbox_data: dict[str, Any]) -> None:
    """Bubble a bbox-click signal up to the enclosing ImagePreviewWidget.

    Walks the parent chain because the view is a nested child of the
    preview widget (which owns the ``bbox_clicked`` signal). Extracted
    from the inline click handler in Phase 55 audit F-8 so the rect
    and label pass loops can share it.
    """
    w = view.parentWidget()
    while w is not None and not isinstance(w, ImagePreviewWidget):
        w = w.parentWidget()
    if w is not None:
        w.bbox_clicked.emit(bbox_data)


def _bbox_tooltip(bbox: dict[str, Any]) -> str:
    """Render a bbox dict as a multi-line tooltip."""
    # Phase 6A (NIT-5): i18n-wrap the field labels so the tooltip
    # translates on language switch. Species and numeric values are
    # not translated (they're data, not chrome).
    parts = []
    species = bbox.get("species")
    if species:
        parts.append(f"<b>{species}</b>")
    confidence = bbox.get("confidence")
    if isinstance(confidence, (int, float)):
        parts.append(i18n._tr("preview.tooltip.confidence").format(value=f"{confidence:.2f}"))
    coords = bbox.get("bbox") or bbox.get("bounding_box")
    if coords and len(coords) == 4:
        # 2026-10-24 (frontend audit F2): corner form [x1, y1, x2, y2]
        # (same fix as _overlay_bboxes) — the derived width/height is
        # x2-x1 / y2-y1, not the raw third/fourth element.
        x1, y1, x2, y2 = coords
        try:
            w = float(x2) - float(x1)
            h = float(y2) - float(y1)
        except (TypeError, ValueError):
            w = h = 0.0
        parts.append(
            i18n._tr("preview.tooltip.coords_xy").format(x=f"{float(x1):.0f}", y=f"{float(y1):.0f}")
        )
        parts.append(i18n._tr("preview.tooltip.coords_wh").format(w=f"{w:.0f}", h=f"{h:.0f}"))
    family = (
        (((bbox.get("metadata") or {}).get("paleodb") or {}).get("taxonomy") or {}).get("family")
        if bbox.get("metadata")
        else None
    )
    if family:
        parts.append(i18n._tr("preview.tooltip.family").format(name=family))
    return "<br>".join(parts) if parts else ""
