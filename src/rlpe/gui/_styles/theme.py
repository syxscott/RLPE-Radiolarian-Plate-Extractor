"""Theme selection and widget re-polish."""

from __future__ import annotations

from .dark import DARK_QSS
from .light import LIGHT_QSS


def apply_theme(app, theme: str) -> None:
    """Apply the requested QSS theme to a ``QApplication``.

    Parameters
    ----------
    app : QApplication
        The running application instance.
    theme : str
        One of ``"light"``, ``"dark"``, or ``"system"``.
    """

    if theme == "dark":
        app.setStyleSheet(DARK_QSS)
    elif theme == "light":
        app.setStyleSheet(LIGHT_QSS)
    else:
        # ``system`` = pick based on Qt's palette hint
        app.setStyleSheet(
            DARK_QSS if app.palette().window().color().lightness() < 128 else LIGHT_QSS
        )

    # Phase 42: re-polish all widgets so any cached QSS styles are
    # refreshed. Without this, widgets that had setProperty() /
    # setStyle() overrides applied BEFORE the theme switch keep
    # stale colours (especially dynamic / hidden tabs that haven't
    # been shown since the switch). This walks all widgets and
    # forces Qt to re-evaluate their stylesheet.
    style = app.style()
    for w in app.allWidgets():
        try:
            w.style().unpolish(w)
            w.style().polish(w)
        except (RuntimeError, AttributeError):
            # Widget may have been deleted, or have no style().
            continue
        # Phase 55 audit MEDIUM-4 fix: Qt6 changed ``QWidget.update()`` to
        # require different argument counts on different subclasses.
        # ``updateGeometry()`` is the most portable shim (1-arg, exists on
        # every widget) — it queues a layout recompute on the next tick.
        # We use a narrow TypeError guard (not bare Exception) so a
        # genuine error in an overridden updateGeometry still surfaces.
        try:
            w.updateGeometry()
        except TypeError:
            # Subclass doesn't accept updateGeometry() — skip.
            pass
        # repaint() is synchronous and immediate; use it only as
        # fallback when updateGeometry failed. The TypeError here catches
        # widgets that override repaint() with an incompatible signature.
        try:
            w.repaint()
        except TypeError:
            pass
