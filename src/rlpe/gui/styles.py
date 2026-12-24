"""QSS styling for the RLPE GUI.

Two themes — Light (default, paper-like) and Dark (research night mode).
The styles target PySide6 / Qt 6 and aim for the look of a polished
scientific desktop app (think: ImageJ, IGV, ChimeraX, Zotero, IgorPro)
— dense info, restrained colour, monospace numerics, no skeuomorphism.
"""

from __future__ import annotations

from ._styles import (
    DARK_QSS,
    FONT_FAMILY_MONO,
    FONT_FAMILY_SANS,
    LIGHT_QSS,
    PROGRESS_BAR_MIN_HEIGHT_PX,
    RADIUS_L,
    RADIUS_M,
    RADIUS_S,
    SPACE_L,
    SPACE_M,
    SPACE_S,
    SPACE_XL,
    SPACE_XS,
    SPACE_XXL,
    apply_theme,
)

__all__ = [
    "DARK_QSS",
    "FONT_FAMILY_MONO",
    "FONT_FAMILY_SANS",
    "LIGHT_QSS",
    "PROGRESS_BAR_MIN_HEIGHT_PX",
    "RADIUS_L",
    "RADIUS_M",
    "RADIUS_S",
    "SPACE_L",
    "SPACE_M",
    "SPACE_S",
    "SPACE_XL",
    "SPACE_XS",
    "SPACE_XXL",
    "apply_theme",
]
