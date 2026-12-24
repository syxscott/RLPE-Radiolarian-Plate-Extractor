"""Light (default) QSS theme, styled like a paper document."""

from __future__ import annotations

from ..constants import PROGRESS_BAR_MIN_HEIGHT_PX
from .tokens import (
    FONT_FAMILY_MONO,
    FONT_FAMILY_SANS,
    RADIUS_M,
    RADIUS_S,
)

LIGHT_QSS = f"""
/* --- Global --- */
QWidget {{
    font-family: {FONT_FAMILY_SANS};
    font-size: 13px;
    color: #1f2933;
    background-color: #f7f9fc;
}}
QMainWindow, QDialog {{
    background-color: #eef1f6;
}}
QToolTip {{
    background-color: #1f2933;
    color: #f7f9fc;
    border: 1px solid #4a5568;
    padding: 4px 6px;
    border-radius: 3px;
}}

/* --- Menu / menubar --- */
QMenuBar {{
    background-color: #ffffff;
    border-bottom: 1px solid #cdd5e0;
    padding: 2px 4px;
}}
QMenuBar::item {{
    background: transparent;
    padding: 6px 12px;
    border-radius: {RADIUS_S}px;
}}
QMenuBar::item:selected, QMenuBar::item:hover {{
    background-color: #d6e4ff;
}}
QMenu {{
    background-color: #ffffff;
    border: 1px solid #cdd5e0;
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: {RADIUS_S}px;
}}
QMenu::item:selected {{
    background-color: #1f77b4;
    color: #ffffff;
}}
QMenu::separator {{
    height: 1px;
    background: #cdd5e0;
    margin: 4px 8px;
}}

/* --- Toolbar --- */
QToolBar {{
    background-color: #ffffff;
    border-bottom: 1px solid #cdd5e0;
    spacing: 6px;
    padding: 4px 8px;
}}
QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    padding: 4px 10px;
    border-radius: {RADIUS_S}px;
    color: #1f2933;
}}
QToolButton:hover {{
    background-color: #d6e4ff;
    border: 1px solid #1f77b4;
}}
QToolButton:pressed {{
    background-color: #1f77b4;
    color: #ffffff;
}}

/* --- Statusbar --- */
QStatusBar {{
    background-color: #1f2933;
    color: #cdd5e0;
    padding: 2px 8px;
    font-family: {FONT_FAMILY_MONO};
    font-size: 11px;
}}
QStatusBar::item {{
    border: none;
}}

/* --- Groupboxes --- */
QGroupBox {{
    background-color: #ffffff;
    border: 1px solid #cdd5e0;
    border-radius: {RADIUS_M}px;
    margin-top: 16px;
    padding: 18px 10px 10px 10px;
    font-weight: 600;
    color: #1f2933;
}}
/* Phase 36: drop the blue "title badge" subcontrol — it was
   clipping the title text to its first 4 characters when the
   subcontrol's geometry was computed before QGroupBox had its
   final width. Instead use a plain title above the border. */
QGroupBox::title {{
    subcontrol-origin: padding;
    subcontrol-position: top left;
    padding: 0 4px;
    left: 8px;
    color: #1f2933;
    background-color: transparent;
}}

/* --- Inputs --- */
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: #ffffff;
    color: #1f2933;
    border: 1px solid #cdd5e0;
    border-radius: {RADIUS_S}px;
    /* Phase 36: vertical padding 2px (was 4) so a 30-px tall row
       leaves 26 px for the inner lineedit / arrows. The previous
       4px padding stole 8 px and pushed the spinbox arrows OUTSIDE
       the widget rectangle. */
    padding: 2px 8px;
    selection-background-color: #1f77b4;
    selection-color: #ffffff;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QPlainTextEdit:focus, QTextEdit:focus {{
    border: 1px solid #1f77b4;
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    background-color: #eef1f6;
    color: #7f7f7f;
}}
QPlainTextEdit, QTextEdit {{
    font-family: {FONT_FAMILY_MONO};
    font-size: 12px;
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 18px;
    border-left: 1px solid #cdd5e0;
}}
/* Phase 36: keep spinbox up/down buttons inside the widget rect. */
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    width: 16px;
    subcontrol-origin: border;
}}
QSpinBox::up-button {{ subcontrol-position: top right; }}
QSpinBox::down-button {{ subcontrol-position: bottom right; }}
QDoubleSpinBox::up-button {{ subcontrol-position: top right; }}
QDoubleSpinBox::down-button {{ subcontrol-position: bottom right; }}

/* --- Buttons --- */
QPushButton {{
    background-color: #ffffff;
    color: #1f2933;
    border: 1px solid #cdd5e0;
    border-radius: {RADIUS_S}px;
    padding: 6px 16px;
    /* Phase 35: bumped from 22 → 30 so buttons inside QFormLayout rows
       are the same height as QSpinBox / QComboBox / QLineEdit, and
       the text never clips at 150% DPI or under the QSS dark theme. */
    min-height: 30px;
}}
QPushButton:hover {{
    background-color: #d6e4ff;
    border: 1px solid #1f77b4;
}}
QPushButton:pressed {{
    background-color: #1f77b4;
    color: #ffffff;
}}
QPushButton:disabled {{
    background-color: #eef1f6;
    color: #7f7f7f;
    border: 1px solid #eef1f6;
}}
QPushButton#primary,
QPushButton[class="primary"] {{
    background-color: #1f77b4;
    color: #ffffff;
    border: 1px solid #1f77b4;
    font-weight: 600;
}}
QPushButton#primary:hover,
QPushButton[class="primary"]:hover {{
    background-color: #2e8bc0;
    border: 1px solid #2e8bc0;
}}
QPushButton#danger {{
    background-color: #d62728;
    color: #ffffff;
    border: 1px solid #d62728;
}}
QPushButton#danger:hover {{
    background-color: #e84545;
    border: 1px solid #e84545;
}}
QPushButton#flat {{
    background: transparent;
    border: 1px solid transparent;
}}
QPushButton#flat:hover {{
    background-color: #eef1f6;
}}

/* --- Checkboxes / radios --- */
QCheckBox, QRadioButton {{
    spacing: 6px;
    color: #1f2933;
    /* Phase 35: ensure the checkbox row in QFormLayout is the same
       height as the spinbox/combobox/lineedit rows so long labels
       like "Enable PBDB enrichment (taxonomy + occurrences)" wrap
       cleanly instead of clipping to ~16 px. */
    min-height: 30px;
    padding: 2px 0;
}}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid #4a5568;
    border-radius: 3px;
    background: #ffffff;
}}
QRadioButton::indicator {{
    border-radius: 8px;
}}
QCheckBox::indicator:checked {{
    background-color: #1f77b4;
    border: 1px solid #1f77b4;
    image: url(none);
}}
QRadioButton::indicator:checked {{
    background-color: #1f77b4;
    border: 4px solid #ffffff;
}}

/* --- Tabs --- */
QTabWidget::pane {{
    border: 1px solid #cdd5e0;
    background: #ffffff;
    border-radius: 0 0 {RADIUS_M}px {RADIUS_M}px;
}}
QTabBar::tab {{
    background: #eef1f6;
    color: #1f2933;
    padding: 8px 18px;
    margin-right: 1px;
    border: 1px solid #cdd5e0;
    border-bottom: none;
    border-top-left-radius: {RADIUS_M}px;
    border-top-right-radius: {RADIUS_M}px;
}}
QTabBar::tab:selected {{
    background: #ffffff;
    color: #1f77b4;
    font-weight: 600;
    border-bottom: 1px solid #ffffff;
}}
QTabBar::tab:hover:!selected {{
    background: #d6e4ff;
}}

/* --- Tables --- */
QTableWidget, QTableView, QTreeView, QTreeWidget, QListWidget {{
    background-color: #ffffff;
    alternate-background-color: #f7f9fc;
    gridline-color: #eef1f6;
    border: 1px solid #cdd5e0;
    border-radius: {RADIUS_M}px;
    selection-background-color: #1f77b4;
    selection-color: #ffffff;
}}
QHeaderView::section {{
    background-color: #eef1f6;
    color: #1f2933;
    padding: 6px 10px;
    border: none;
    border-right: 1px solid #cdd5e0;
    border-bottom: 1px solid #cdd5e0;
    font-weight: 600;
}}
QHeaderView::section:last {{
    border-right: none;
}}
QTableCornerButton::section {{
    background-color: #eef1f6;
    border: none;
}}

/* --- Progress bars --- */
QProgressBar {{
    background-color: #eef1f6;
    color: #1f2933;
    border: 1px solid #cdd5e0;
    border-radius: {RADIUS_S}px;
    text-align: center;
    min-height: {PROGRESS_BAR_MIN_HEIGHT_PX}px;
}}
QProgressBar::chunk {{
    background-color: #1f77b4;
    border-radius: {RADIUS_S}px;
}}
QProgressBar::chunk[status="failed"] {{
    background-color: #d62728;
}}
QProgressBar::chunk[status="done"] {{
    background-color: #2ca02c;
}}

/* --- Scrollbars --- */
QScrollBar:vertical {{
    background: #f7f9fc;
    width: 12px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: #cdd5e0;
    min-height: 24px;
    border-radius: 6px;
}}
QScrollBar::handle:vertical:hover {{
    background: #4a5568;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
    background: none;
}}
QScrollBar:horizontal {{
    background: #f7f9fc;
    height: 12px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: #cdd5e0;
    min-width: 24px;
    border-radius: 6px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
    background: none;
}}

/* --- Splitter --- */
QSplitter::handle {{
    background-color: #cdd5e0;
}}
QSplitter::handle:horizontal {{
    height: 2px;
}}
QSplitter::handle:vertical {{
    width: 2px;
}}

/* --- Frames (used for box layouts) --- */
QFrame[frameShape="4"], QFrame[frameShape="5"], QFrame[frameShape="6"] {{
    color: #cdd5e0;
}}

/* --- Status badges (small colour-coded labels) --- */
QLabel#statusQueued   {{ color: #7f7f7f; font-weight: 600; }}
QLabel#statusRunning  {{ color: #1f77b4; font-weight: 600; }}
QLabel#statusDone     {{ color: #2ca02c; font-weight: 600; }}
QLabel#statusFailed   {{ color: #d62728; font-weight: 600; }}
QLabel#statusCancelled{{ color: #ff7f0e; font-weight: 600; }}

QLabel#caption {{
    font-family: {FONT_FAMILY_MONO};
    font-size: 12px;
    color: #1f2933;
    background-color: #f7f9fc;
    padding: 4px 6px;
    border-radius: 3px;
}}
QLabel#metric {{
    font-family: {FONT_FAMILY_MONO};
    font-size: 14px;
    font-weight: 600;
    color: #1f77b4;
}}
QLabel#metricLabel {{
    font-size: 11px;
    color: #4a5568;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}
QLabel#sectionTitle {{
    font-size: 16px;
    font-weight: 700;
    color: #1f2933;
    padding-bottom: 4px;
    border-bottom: 2px solid #1f77b4;
}}
QLabel#warning {{
    color: #ff7f0e;
}}
QLabel#error {{
    color: #d62728;
    font-weight: 600;
}}
QLabel#success {{
    color: #2ca02c;
    font-weight: 600;
}}
"""
