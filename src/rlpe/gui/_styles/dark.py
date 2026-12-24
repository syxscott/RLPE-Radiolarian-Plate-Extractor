"""Dark (research night mode) QSS theme."""

from __future__ import annotations

from ..constants import PROGRESS_BAR_MIN_HEIGHT_PX
from .tokens import (
    FONT_FAMILY_MONO,
    FONT_FAMILY_SANS,
    RADIUS_M,
    RADIUS_S,
)

DARK_QSS = f"""
QWidget {{
    font-family: {FONT_FAMILY_SANS};
    font-size: 13px;
    color: #e2e8f0;
    background-color: #1a202c;
}}
QMainWindow, QDialog {{
    background-color: #171923;
}}
QToolTip {{
    background-color: #e2e8f0;
    color: #1a202c;
    border: 1px solid #4a5568;
    padding: 4px 6px;
    border-radius: 3px;
}}
QMenuBar {{
    background-color: #1f2937;
    border-bottom: 1px solid #2d3748;
    padding: 2px 4px;
}}
QMenuBar::item {{
    background: transparent;
    padding: 6px 12px;
    border-radius: {RADIUS_S}px;
}}
QMenuBar::item:selected, QMenuBar::item:hover {{
    background-color: #2c5282;
}}
QMenu {{
    background-color: #1f2937;
    border: 1px solid #2d3748;
    padding: 4px;
    color: #e2e8f0;
}}
QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: {RADIUS_S}px;
}}
QMenu::item:selected {{
    background-color: #3182ce;
    color: #ffffff;
}}
QToolBar {{
    background-color: #1f2937;
    border-bottom: 1px solid #2d3748;
    spacing: 6px;
    padding: 4px 8px;
}}
QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    padding: 4px 10px;
    border-radius: {RADIUS_S}px;
    color: #e2e8f0;
}}
QToolButton:hover {{
    background-color: #2c5282;
    border: 1px solid #3182ce;
}}
QToolButton:pressed {{
    background-color: #3182ce;
    color: #ffffff;
}}
QStatusBar {{
    background-color: #0f1419;
    color: #a0aec0;
    padding: 2px 8px;
    font-family: {FONT_FAMILY_MONO};
    font-size: 11px;
}}
QGroupBox {{
    background-color: #1f2937;
    border: 1px solid #2d3748;
    border-radius: {RADIUS_M}px;
    margin-top: 16px;
    padding: 18px 10px 10px 10px;
    font-weight: 600;
    color: #e2e8f0;
}}
/* Phase 36: drop the blue "title badge" subcontrol (same as
   light theme) — it was clipping the title text. Plain title
   above the border. */
QGroupBox::title {{
    subcontrol-origin: padding;
    subcontrol-position: top left;
    padding: 0 4px;
    left: 8px;
    color: #e2e8f0;
    background-color: transparent;
}}
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: #0f1419;
    color: #e2e8f0;
    border: 1px solid #2d3748;
    border-radius: {RADIUS_S}px;
    /* Phase 36: same fix as light theme — vertical padding 2px so
       the spinbox up/down arrows fit inside the 30-px row. */
    padding: 2px 8px;
    selection-background-color: #3182ce;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QPlainTextEdit:focus, QTextEdit:focus {{
    border: 1px solid #3182ce;
}}
QPlainTextEdit, QTextEdit {{
    font-family: {FONT_FAMILY_MONO};
    font-size: 12px;
}}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    width: 16px;
    subcontrol-origin: border;
}}
QSpinBox::up-button {{ subcontrol-position: top right; }}
QSpinBox::down-button {{ subcontrol-position: bottom right; }}
QDoubleSpinBox::up-button {{ subcontrol-position: top right; }}
QDoubleSpinBox::down-button {{ subcontrol-position: bottom right; }}
QPushButton {{
    background-color: #1f2937;
    color: #e2e8f0;
    border: 1px solid #2d3748;
    border-radius: {RADIUS_S}px;
    padding: 6px 16px;
    /* Phase 35: bumped from 22 → 30 for parity with form-input rows. */
    min-height: 30px;
}}
QPushButton:hover {{
    background-color: #2c5282;
    border: 1px solid #3182ce;
}}
QPushButton:pressed {{
    background-color: #3182ce;
    color: #ffffff;
}}
QPushButton:disabled {{
    background-color: #1a202c;
    color: #4a5568;
    border: 1px solid #1f2937;
}}
QPushButton#primary,
QPushButton[class="primary"] {{
    background-color: #3182ce;
    color: #ffffff;
    border: 1px solid #3182ce;
    font-weight: 600;
}}
QPushButton#primary:hover,
QPushButton[class="primary"]:hover {{
    background-color: #4299e1;
    border: 1px solid #4299e1;
}}
QPushButton#danger,
QPushButton[class="danger"] {{
    background-color: #e53e3e;
    color: #ffffff;
    border: 1px solid #e53e3e;
}}
QPushButton#danger:hover,
QPushButton[class="danger"]:hover {{
    background-color: #f56565;
    border: 1px solid #f56565;
}}
QPushButton#flat {{
    background: transparent;
    border: 1px solid transparent;
}}
QPushButton#flat:hover {{
    background-color: #2d3748;
}}
QCheckBox, QRadioButton {{
    spacing: 6px;
    color: #e2e8f0;
    /* Phase 35: same as the light theme — min-height 30px + 2px
       vertical padding keeps long checkbox labels readable. */
    min-height: 30px;
    padding: 2px 0;
}}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid #4a5568;
    border-radius: 3px;
    background: #0f1419;
}}
QRadioButton::indicator {{
    border-radius: 8px;
}}
QCheckBox::indicator:checked {{
    background-color: #3182ce;
    border: 1px solid #3182ce;
}}
QRadioButton::indicator:checked {{
    background-color: #3182ce;
    border: 4px solid #0f1419;
}}
QTabWidget::pane {{
    border: 1px solid #2d3748;
    background: #1f2937;
    border-radius: 0 0 {RADIUS_M}px {RADIUS_M}px;
}}
QTabBar::tab {{
    background: #1a202c;
    color: #e2e8f0;
    padding: 8px 18px;
    margin-right: 1px;
    border: 1px solid #2d3748;
    border-bottom: none;
    border-top-left-radius: {RADIUS_M}px;
    border-top-right-radius: {RADIUS_M}px;
}}
QTabBar::tab:selected {{
    background: #1f2937;
    color: #63b3ed;
    font-weight: 600;
}}
QTabBar::tab:hover:!selected {{
    background: #2d3748;
}}
QTableWidget, QTableView, QTreeView, QTreeWidget, QListWidget {{
    background-color: #1f2937;
    alternate-background-color: #1a202c;
    gridline-color: #2d3748;
    border: 1px solid #2d3748;
    border-radius: {RADIUS_M}px;
    selection-background-color: #3182ce;
    selection-color: #ffffff;
}}
QHeaderView::section {{
    background-color: #1a202c;
    color: #e2e8f0;
    padding: 6px 10px;
    border: none;
    border-right: 1px solid #2d3748;
    border-bottom: 1px solid #2d3748;
    font-weight: 600;
}}
QProgressBar {{
    background-color: #0f1419;
    color: #e2e8f0;
    border: 1px solid #2d3748;
    border-radius: {RADIUS_S}px;
    text-align: center;
    /* Phase F-3 MINOR: shared constant — see LIGHT_QSS for the
       canonical reference. */
    min-height: {PROGRESS_BAR_MIN_HEIGHT_PX}px;
}}
QProgressBar::chunk {{
    background-color: #3182ce;
    border-radius: {RADIUS_S}px;
}}
QScrollBar:vertical {{
    background: #1a202c;
    width: 12px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: #4a5568;
    min-height: 24px;
    border-radius: 6px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
    background: none;
}}
QScrollBar:horizontal {{
    background: #1a202c;
    height: 12px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: #4a5568;
    min-width: 24px;
    border-radius: 6px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
    background: none;
}}
QSplitter::handle {{
    background-color: #2d3748;
}}
QLabel#statusQueued   {{ color: #a0aec0; font-weight: 600; }}
QLabel#statusRunning  {{ color: #63b3ed; font-weight: 600; }}
QLabel#statusDone     {{ color: #68d391; font-weight: 600; }}
QLabel#statusFailed   {{ color: #fc8181; font-weight: 600; }}
QLabel#statusCancelled{{ color: #f6ad55; font-weight: 600; }}
QLabel#caption {{
    font-family: {FONT_FAMILY_MONO};
    font-size: 12px;
    color: #e2e8f0;
    background-color: #0f1419;
    padding: 4px 6px;
    border-radius: 3px;
}}
QLabel#metric {{
    font-family: {FONT_FAMILY_MONO};
    font-size: 14px;
    font-weight: 600;
    color: #63b3ed;
}}
QLabel#metricLabel {{
    font-size: 11px;
    color: #a0aec0;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}
QLabel#sectionTitle {{
    font-size: 16px;
    font-weight: 700;
    color: #e2e8f0;
    padding-bottom: 4px;
    border-bottom: 2px solid #3182ce;
}}
QLabel#warning {{
    color: #f6ad55;
}}
QLabel#error {{
    color: #fc8181;
    font-weight: 600;
}}
QLabel#success {{
    color: #68d391;
    font-weight: 600;
}}
"""
