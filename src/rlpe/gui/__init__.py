"""RLPE GUI — Qt6 desktop application for radiolarian plate extraction.

Phase 32 + 33 deliver a complete native desktop GUI built on
PySide6 / Qt6. This package does not duplicate the FastAPI web UI;
it is a parallel interface that uses the same underlying
``RadiolarianPipeline`` class. Both surfaces can coexist.

Entry point: ``python main.py`` (or ``rlpe-gui`` script).
"""

from .constants import APP_VERSION as __version__

# the PEP 562 __getattr__ below resolves main / run_app lazily from
# rlpe.gui.app; pylint's E0603 does not credit module-level __getattr__
__all__ = ["main", "run_app", "__version__"]  # pylint: disable=undefined-all-variable


def __getattr__(name: str):
    # PEP 562 lazy re-export: importing rlpe.gui must NOT drag PySide6 in
    # (headless environments and the GUI runtime auto-skip logic depend on
    # that); the real implementations live in rlpe.gui.app.
    if name in ("main", "run_app"):
        from . import app

        return getattr(app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
