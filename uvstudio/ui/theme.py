"""Dunkles, modernes Qt-Theme."""
from PySide6.QtGui import QColor, QFont, QPalette

ACCENT = "#4f8cff"
BG = "#17191e"
PANEL = "#1f2228"
PANEL2 = "#262a31"
BORDER = "#30353d"
TEXT = "#e3e6eb"
MUTED = "#8a919c"

STYLESHEET = f"""
* {{ color: {TEXT}; font-size: 9.5pt; }}
QMainWindow, QWidget {{ background: {BG}; }}
QMenuBar {{ background: {BG}; border-bottom: 1px solid {BORDER}; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {PANEL2}; }}
QMenu {{ background: {PANEL}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 5px 22px; border-radius: 4px; }}
QToolBar {{ background: {BG}; border: none; border-bottom: 1px solid {BORDER}; spacing: 4px; padding: 4px; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 5px 10px; }}
QToolButton:hover {{ background: {PANEL2}; border-color: {BORDER}; }}
QToolButton:checked {{ background: rgba(79,140,255,0.22); border-color: {ACCENT}; color: white; }}
QPushButton {{ background: {PANEL2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {MUTED}; }}
QPushButton#primary {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 600; }}
QPushButton#primary:hover {{ background: #6a9dff; }}
QPushButton:checked {{ background: rgba(79,140,255,0.28); border-color: {ACCENT}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: {PANEL}; border: none; }}
QGroupBox {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 8px; margin-top: 14px; padding: 10px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {MUTED}; font-weight: 600; text-transform: uppercase; }}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{ background: {PANEL2}; border: 1px solid {BORDER}; border-radius: 5px; padding: 4px 6px; }}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {PANEL}; selection-background-color: {ACCENT}; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 14px; margin: -6px 0; border-radius: 7px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QProgressBar {{ background: {PANEL2}; border: 1px solid {BORDER}; border-radius: 4px; height: 8px; text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QStatusBar {{ background: {BG}; border-top: 1px solid {BORDER}; color: {MUTED}; }}
QSplitter::handle {{ background: {BORDER}; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#title {{ font-size: 11pt; font-weight: 600; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border-radius: 4px; border: 1px solid {BORDER}; background: {PANEL2}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QScrollBar:vertical {{ background: {PANEL}; width: 10px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QToolTip {{ background: {PANEL2}; border: 1px solid {BORDER}; color: {TEXT}; padding: 4px; }}
"""


def apply_theme(app):
    app.setStyle("Fusion")
    f = QFont("Segoe UI Variable Text")
    f.setStyleHint(QFont.SansSerif)
    f.setPointSizeF(9.5)
    app.setFont(f)
    pal = QPalette()
    for role, col in [(QPalette.Window, BG), (QPalette.Base, PANEL2), (QPalette.Text, TEXT),
                      (QPalette.WindowText, TEXT), (QPalette.Button, PANEL2),
                      (QPalette.ButtonText, TEXT), (QPalette.Highlight, ACCENT),
                      (QPalette.HighlightedText, "#ffffff"), (QPalette.ToolTipBase, PANEL2),
                      (QPalette.ToolTipText, TEXT)]:
        pal.setColor(role, QColor(col))
    app.setPalette(pal)
    app.setStyleSheet(STYLESHEET)
