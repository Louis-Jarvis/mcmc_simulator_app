"""Desktop colours and the small set of Qt styles used by the application."""

from PySide6.QtGui import QColor, QFont, QPalette

BACKGROUND = "#11171e"
SURFACE = "#19222c"
FIELD = "#202c38"
TEXT = "#e3eaf1"
MUTED = "#9cabbc"
BORDER = "#2c3947"
ACCENT = "#73d7bf"

STYLE = """
QMainWindow, QWidget { background: #11171e; color: #e3eaf1; }
QWidget#settings, QWidget#samplerSettings, QGroupBox { background: #19222c; }
QWidget#settings { border-radius: 12px; }
QWidget#plotPage, QWidget#tracePage, QWidget#histPage { background: #19222c; }
QLabel { background: transparent; }
QLabel#appTitle { font-size: 20px; font-weight: 600; }
QLabel#modelName { color: #9cabbc; font-size: 14px; }
QLabel#sectionTitle { font-size: 13px; font-weight: 600; }
QLabel#runState {
    background: #203b37; color: #9ce7d4; border-radius: 12px; padding: 5px 12px;
}
QLabel#sampleCount { color: #a8b6c6; }
QWidget#settings QLabel { color: #a8b6c6; }
QWidget#settings QLabel#sectionTitle { color: #e3eaf1; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: #202c38; border: 1px solid #354454; border-radius: 6px;
    padding: 7px 9px; min-height: 18px; selection-background-color: #37675f;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: #73d7bf;
}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
    color: #a8b6c6; background: #1c2732; border-color: #2a3745;
}
QComboBox { padding-right: 24px; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView {
    background: #202c38; selection-background-color: #31483f;
    color: #e3eaf1; border: 1px solid #354454; padding: 6px;
}
QGroupBox { border: none; margin-top: 25px; padding-top: 6px; font-weight: 500; }
QGroupBox::title { subcontrol-origin: margin; left: 0; top: 0; color: #e3eaf1; }
QPushButton {
    background: #202c38; color: #e3eaf1; border: 1px solid #354454;
    border-radius: 6px; padding: 8px 16px; min-height: 18px;
}
QPushButton:hover { background: #2b3a48; border-color: #4e6174; }
QPushButton:pressed { background: #344654; }
QPushButton:focus { border-color: #73d7bf; }
QPushButton:disabled { color: #77889a; background: #18222c; border-color: #283442; }
QPushButton#runButton {
    background: #73d7bf;
    color: #112c25;
    border-color: #73d7bf;
    font-weight: 600;
}
QPushButton#runButton:hover { background: #94e3cf; }
QPushButton#runButton:disabled {
    background: #25463f;
    color: #92b7ac;
    border-color: #25463f;
}
QPushButton#resetButton, QPushButton#saveButton {
    background: transparent;
    border-color: transparent;
}
QPushButton#resetButton:hover, QPushButton#saveButton:hover { background: #202c38; }
QTabWidget::pane { border: none; background: #19222c; border-radius: 10px; }
QTabBar { background: transparent; }
QTabBar::tab {
    background: transparent; color: #9cabbc; padding: 11px 18px;
    border: none; border-bottom: 2px solid transparent; margin-right: 4px;
}
QTabBar::tab:selected { color: #e3eaf1; border-bottom-color: #73d7bf; }
QTabBar::tab:hover { color: #e3eaf1; }
QScrollArea, QScrollArea > QWidget > QWidget { border: none; background: #19222c; }
QGraphicsView { border: none; background: #19222c; }
QSplitter::handle { background: #11171e; width: 14px; }
QScrollBar:vertical { width: 7px; background: transparent; margin: 2px; }
QScrollBar::handle:vertical {
    background: #405061;
    border-radius: 3px;
    min-height: 24px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
QSlider::groove:horizontal { background: #2c3947; height: 4px; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #73d7bf; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #a5e9d9;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
QSlider::handle:horizontal:disabled { background: #526371; }
QTableWidget {
    background: #19222c;
    border: none;
    gridline-color: #2c3947;
    selection-background-color: #2b4543;
}
QTableWidget::item { padding: 10px; }
QHeaderView::section {
    background: #202c38;
    color: #a8b6c6;
    padding: 12px;
    border: none;
}
QStatusBar { background: #11171e; color: #9cabbc; font-size: 11px; }
QStatusBar::item { border: none; }
QToolTip {
    background: #263543;
    color: #e3eaf1;
    border: 1px solid #405061;
    padding: 7px;
}
"""


def apply_theme(window):
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: BACKGROUND,
        QPalette.ColorRole.WindowText: TEXT,
        QPalette.ColorRole.Base: SURFACE,
        QPalette.ColorRole.AlternateBase: FIELD,
        QPalette.ColorRole.Text: TEXT,
        QPalette.ColorRole.Button: FIELD,
        QPalette.ColorRole.ButtonText: TEXT,
        QPalette.ColorRole.Highlight: ACCENT,
        QPalette.ColorRole.HighlightedText: BACKGROUND,
        QPalette.ColorRole.ToolTipBase: FIELD,
        QPalette.ColorRole.ToolTipText: TEXT,
    }
    for role, colour in roles.items():
        palette.setColor(role, QColor(colour))
    window.setPalette(palette)
    font = QFont(window.font())
    font.setPointSize(11)
    window.setFont(font)
    window.setStyleSheet(STYLE)
