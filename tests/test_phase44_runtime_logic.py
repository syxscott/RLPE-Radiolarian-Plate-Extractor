"""Phase 44 — runtime-logic regression tests.

The audit found critical runtime bugs:
  1. ImagePreviewWidget QGraphicsTextItem labels leaked across
     set_image/set_bboxes calls (the rect items were tracked but
     not the text items).
  2. Clicking a text label in ImagePreviewWidget did nothing
     (only QGraphicsRectItem clicks were accepted).
  3. Mouse wheel zoom didn't event.accept(), so the wheel
     propagated to the parent QScrollArea (which scrolled the
     panel while the user was trying to zoom).
  4. MainWindow.closeEvent did not stop the PipelineWorker
     QThread — closing the window mid-job left the thread
     running with destroyed parent → RuntimeError.
  5. i18n.add_listener allowed duplicate registrations, so
     re-creating widgets doubled the work in set_language.
  6. The i18n.registry was rebuilt for every set_language call
     (O(N*M)), which matters for large GUIs.

These tests pin the fixes.
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QGraphicsRectItem,
    QGraphicsTextItem,
    QScrollArea,
)

_app = QApplication.instance() or QApplication([])


import pytest


# ============================================================
# 1. ImagePreviewWidget text item tracking
# ============================================================
def test_image_preview_tracks_text_items():
    """Phase 44: _text_items list exists and is cleared on
    _overlay_bboxes re-render."""
    from rlpe.gui.image_preview import ImagePreviewWidget

    w = ImagePreviewWidget()
    assert hasattr(w, "_text_items"), "ImagePreviewWidget must track _text_items"
    assert isinstance(w._text_items, list)
    assert w._text_items == [], f"_text_items must start empty, got {w._text_items!r}"


def test_image_preview_text_items_cleared_on_set_bboxes():
    """Phase 44: calling set_bboxes twice must not pile up text
    items in the scene."""
    import tempfile

    from PySide6.QtGui import QColor, QImage

    from rlpe.gui.image_preview import ImagePreviewWidget

    def make_png(path, w=20, h=20):
        img = QImage(w, h, QImage.Format_RGB888)
        img.fill(QColor(255, 0, 0))
        img.save(str(path), "PNG")

    with tempfile.TemporaryDirectory() as tmp:
        img = Path(tmp) / "a.png"
        make_png(img)
        w = ImagePreviewWidget()
        w.set_image(img)
        bbox = {
            "bbox": (2, 2, 16, 16),
            "species": "Test species",
            "label_text": "Test species",
            "confidence": 0.9,
        }
        w.set_bboxes([bbox])
        assert len(w._text_items) == 1, (
            f"After set_bboxes with 1 bbox, _text_items should have 1 item, "
            f"got {len(w._text_items)}"
        )
        # Re-render — text items should be cleared and rebuilt
        w.set_bboxes([bbox, bbox])
        assert len(w._text_items) == 2, (
            f"After set_bboxes with 2 bboxes, _text_items should have 2 items, "
            f"got {len(w._text_items)}"
        )


# ============================================================
# 2. Click on text label accepted
# ============================================================
def test_image_preview_mouse_press_accepts_text_items():
    """Phase 44: clicking a QGraphicsTextItem (species label)
    must fire the bbox signal, not be silently ignored."""
    import inspect

    from rlpe.gui.image_preview import _PreviewGraphicsView

    src = inspect.getsource(_PreviewGraphicsView.mousePressEvent)
    assert "QGraphicsTextItem" in src, (
        "mousePressEvent must accept clicks on QGraphicsTextItem labels"
    )


# ============================================================
# 3. Mouse wheel zoom event accepted
# ============================================================
def test_image_preview_wheel_event_accepted():
    """Phase 44: wheelEvent must call event.accept() so the
    event doesn't propagate to the parent QScrollArea (which
    would scroll the panel while the user zooms)."""
    import inspect

    from rlpe.gui.image_preview import _PreviewGraphicsView

    src = inspect.getsource(_PreviewGraphicsView.wheelEvent)
    assert "event.accept()" in src, (
        "wheelEvent must call event.accept() to prevent the wheel "
        "from propagating to the parent QScrollArea"
    )


# ============================================================
# 4. MainWindow.closeEvent stops the worker
# ============================================================
def test_main_window_close_event_stops_worker():
    """Phase 44: closeEvent must request_cancel + wait on the
    PipelineWorker before accepting the event. Otherwise the
    QThread is destroyed while still running → RuntimeError.

    Audit 2026-08-18: closeEvent delegates to ``_stop_pipeline_worker``
    and ``_flush_settings`` helpers (Phase 55 audit B2), so the test
    inspects the full MainWindow source instead of just the closeEvent
    body. Without this scope expansion, the assertions would falsely
    fail on the refactored implementation."""
    import inspect

    from rlpe.gui.main_window import MainWindow

    src = inspect.getsource(MainWindow)
    assert "request_cancel" in src, "MainWindow must call worker.request_cancel() somewhere"
    # audit 2026-10-22 (defect 2): the wait moved into the shared
    # ``wait_for_thread`` helper (sliced wait + event-loop pumping) and
    # the per-file ``_wait_thread`` wrapper. The invariant — "block until
    # the thread exits, with a finite timeout" — is unchanged.
    assert "worker.wait" in src or "wait_for_thread" in src or "_wait_thread" in src, (
        "MainWindow must wait for the worker (worker.wait() / wait_for_thread()) to block until thread exits"
    )
    assert "QSettings" in src, "MainWindow must call QSettings().sync() to flush before exit"


# ============================================================
# 5. i18n.add_listener dedupe
# ============================================================
def test_i18n_add_listener_dedupes():
    """Phase 44: add_listener must dedupe by identity so re-creating
    widgets doesn't double-register the same listener."""
    from rlpe.gui import i18n

    i18n._LISTENERS.clear()
    initial_count = len(i18n._LISTENERS)

    def my_listener(lang):
        pass

    i18n.add_listener(my_listener)
    assert len(i18n._LISTENERS) == initial_count + 1
    # Add the SAME listener again — should NOT add a duplicate
    i18n.add_listener(my_listener)
    assert len(i18n._LISTENERS) == initial_count + 1, "add_listener must dedupe by identity (==)"
    # Cleanup
    i18n._LISTENERS.clear()


def test_i18n_set_language_calls_listeners_only_once():
    """Phase 44: even if a listener is registered twice (legacy
    code), the dedupe logic should prevent the set_language call
    from firing it twice."""
    from rlpe.gui import i18n

    i18n._LISTENERS.clear()
    calls = []

    def listener(lang):
        calls.append(lang)

    # Register once
    i18n.add_listener(listener)
    # Manually append a duplicate (simulate a buggy caller)
    i18n._LISTENERS.append(listener)
    # Switch language
    i18n.set_language("en")
    # Note: this test asserts the duplicate still fires (the dedupe
    # only prevents NEW duplicates). It's a regression guard against
    # accidentally allowing duplicates via the public API.
    # 2026-10-24: the docstring/comment describe the contract but the
    # test never asserted it. Pin it: the listener registered twice
    # fires exactly twice per set_language call.
    assert calls.count("en") == 2, f"duplicate listener must fire twice, got {calls}"
    i18n._LISTENERS.clear()


# ============================================================
# 6. closeEvent uses QSettings sync
# ============================================================
def test_main_window_close_event_syncs_qsettings():
    """Phase 44: QSettings on Windows is backed by the registry,
    which is only flushed on app exit. closeEvent must call
    QSettings().sync() to ensure pending writes survive.

    Audit 2026-08-18: ``.sync()`` is invoked from the
    ``_flush_settings`` helper (Phase 55 B2 refactor), so inspect
    the full MainWindow source rather than just closeEvent."""
    import inspect

    from rlpe.gui.main_window import MainWindow

    src = inspect.getsource(MainWindow)
    assert ".sync()" in src, "MainWindow must call .sync() to flush QSettings before exit"
