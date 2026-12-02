from string import Template

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


THEME_CHOICES = (
    ("Светлая", "light"),
    ("Тёмная", "dark"),
    ("Графит", "graphite"),
    ("Сланец", "slate"),
    ("Шалфей", "sage"),
    ("Чернила", "ink"),
)


def _blend(start: str, end: str, amount: float) -> str:
    base = QColor(start).getRgb()[:3]
    target = QColor(end).getRgb()[:3]
    return QColor(*(round(a + (b - a) * amount) for a, b in zip(base, target))).name()


def _dark_variant(*, window, surface, raised, base, canvas, line, dots, text, muted, primary):
    return {
        "window": window, "surface": surface, "base": base, "button": raised, "raised": raised,
        "hover": _blend(raised, text, .075), "pressed": _blend(surface, primary, .24),
        "line": line, "border": _blend(line, text, .09), "strong_border": _blend(line, text, .30),
        "text": text, "muted": muted, "strong": _blend(text, "#ffffff", .44),
        "disabled": _blend(muted, surface, .26), "primary": primary, "on_primary": canvas,
        "primary_top": _blend(primary, "#ffffff", .12), "primary_bottom": _blend(primary, canvas, .17),
        "active_surface": _blend(surface, primary, .16), "warning": "#f5b774",
        "highlight": _blend(surface, primary, .33), "selected": "#ffffff", "canvas": canvas, "dots": dots,
        "chart_bar": muted, "chart_gap": "#ce677d", "chart_high": primary, "chart_range": primary,
        "chart_shade": "#96" + canvas[1:],
    }


THEMES = {
    "dark": {
        "window": "#151922", "surface": "#1b202a", "base": "#12161e", "button": "#272d37",
        "hover": "#343c49", "pressed": "#494036", "raised": "#282e39", "line": "#303743",
        "border": "#414955", "strong_border": "#656e7a", "text": "#e1e5ec", "muted": "#a7afbc",
        "strong": "#f5f7fa", "disabled": "#78808d", "primary": "#ff850d", "on_primary": "#151922",
        "primary_top": "#fc8e21", "primary_bottom": "#e66b00", "active_surface": "#3b2c25",
        "warning": "#f5b774", "highlight": "#713e17", "selected": "#ffffff", "canvas": "#10151e", "dots": "#303743",
        "chart_bar": "#8895aa", "chart_gap": "#ce677d", "chart_high": "#f1a44d",
        "chart_range": "#f08a2a", "chart_shade": "#96101620",
    },
    "light": {
        "window": "#f1f1f1", "surface": "#f7f7f7", "base": "#ffffff", "button": "#fafafa",
        "hover": "#e8e8e8", "pressed": "#d8d8d8", "raised": "#ffffff", "line": "#d0d0d0",
        "border": "#a9a9a9", "strong_border": "#767676", "text": "#252525", "muted": "#545454",
        "strong": "#171717", "disabled": "#767676", "primary": "#e87916", "on_primary": "#202020",
        "primary_top": "#fba94d", "primary_bottom": "#ed841b", "active_surface": "#f7e5d3",
        "warning": "#874411", "highlight": "#575757", "selected": "#ffffff", "canvas": "#e9e9e9", "dots": "#d0d0d0",
        "chart_bar": "#747474", "chart_gap": "#a33850", "chart_high": "#a85a1c",
        "chart_range": "#545454", "chart_shade": "#8ad4d4d4",
    },
    "graphite": _dark_variant(
        window="#191c22", surface="#20242b", raised="#292e38", base="#181b21", canvas="#111317",
        line="#343b47", dots="#2c323c", text="#e9edf2", muted="#a8b2c2", primary="#ffac61",
    ),
    "slate": _dark_variant(
        window="#162132", surface="#1c2a3e", raised="#26374e", base="#142033", canvas="#0e1624",
        line="#354861", dots="#27394f", text="#e8effc", muted="#aabaaf", primary="#88bafe",
    ),
    "sage": _dark_variant(
        window="#1a241f", surface="#222e27", raised="#2b3a31", base="#17241b", canvas="#101812",
        line="#3b5244", dots="#273c30", text="#e9f1ea", muted="#a8bcaf", primary="#98d2ae",
    ),
    "ink": _dark_variant(
        window="#211c2c", surface="#292239", raised="#342945", base="#211a2e", canvas="#16111e",
        line="#433653", dots="#342745", text="#f0eaf6", muted="#b7abc6", primary="#c1a9ff",
    ),
}

STYLE = Template("""
QWidget { color: $text; font-family: "Segoe UI"; font-size: 13px; }
QMainWindow, QFrame#header, QFrame#status { background: $window; }
QMenuBar, QMenu { background: $surface; border-bottom: 1px solid $line; }
QMenuBar::item { padding: 5px 10px; }
QMenuBar::item:selected, QMenu::item:selected { background: $pressed; color: $strong; }
QToolTip { background: $raised; color: $strong; padding: 5px; border: 1px solid $strong_border; }
QLabel#product { font-size: 23px; font-weight: 650; color: $strong; }
QLabel#muted { color: $muted; }
QLabel#metric { font-size: 21px; font-weight: 600; color: $strong; }
QLabel#section, QLabel#frameNumber { font-weight: 600; color: $text; }
QLabel#warning { color: $warning; }
QLabel#dropTitle { font-size: 20px; font-weight: 600; color: $strong; }
QFrame#header, QFrame#workspaceNavigation { border-bottom: 1px solid $line; background: $window; }
QFrame#status { border-top: 1px solid $line; }
QFrame#hairline { background: $line; }
QFrame#playbackCard, QFrame#plateCard, QFrame#inspectorCard, QFrame#graphCard {
    background: $surface; border: 1px solid $line; border-radius: 9px;
}
QFrame#plateCard[split="true"] { border: 0; border-radius: 0; }
QFrame#dropZone { background: $surface; border: 1px dashed $strong_border; border-radius: 15px; }
QFrame#dropZone[dragging="true"] { background: $active_surface; border-color: $primary; }
QFrame#previewTools { background: $base; border: 1px solid $border; border-radius: 7px; }
QSplitter::handle { background: transparent; width: 6px; }
QSplitter::handle:hover { background: $line; }
QPushButton, QToolButton, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background: $button; border: 1px solid $border; border-radius: 6px; padding: 5px 8px;
}
QComboBox { padding-right: 22px; }
QLineEdit#nodeName { font-size: 20px; font-weight: 600; color: $strong; placeholder-text-color: $strong;
    background: transparent; border: 1px solid transparent; padding: 2px 1px; }
QLineEdit#nodeName:hover, QLineEdit#nodeName:focus { background: $button; border: 1px solid $strong_border; }
QSpinBox, QDoubleSpinBox { padding-right: 16px; }
QPushButton:hover, QToolButton:hover, QComboBox:hover { background: $hover; border-color: $strong_border; }
QPushButton:disabled, QToolButton:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled,
QCheckBox:disabled { color: $disabled; border-color: $line; }
QPushButton:pressed, QPushButton:checked, QToolButton:checked { background: $pressed; border-color: $primary; }
QPushButton#primary {
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 $primary_top,stop:1 $primary_bottom);
    border-color: $primary; color: $on_primary; font-weight: 650; padding: 7px 12px;
}
QPushButton#primary:hover { background: $primary_top; }
QPushButton#primary:disabled { background: $hover; border-color: $border; color: $muted; }
QPushButton#outlinedAccent { border-color: $primary; background: $active_surface; padding: 7px 12px; }
QPushButton#outlinedAccent:hover { background: $hover; }
QPushButton#transport, QToolButton#previewTool { padding: 3px; }
QPushButton#headerAction { padding: 7px 12px; }
QTabWidget::pane { border: 0; top: 0; }
QTabBar::tab { background: $surface; color: $muted; padding: 8px 9px; margin-right: 2px;
               border-top-left-radius: 6px; border-top-right-radius: 6px; border-bottom: 2px solid $line; }
QTabBar::tab:hover { background: $hover; color: $text; }
QTabBar#toolTabs::tab { padding: 8px 13px; }
QTabBar QToolButton { padding: 0; border-radius: 3px; }
QTabBar::tab:selected { background: $active_surface; color: $strong; border-bottom-color: $primary; }
QScrollArea { border: none; }
QScrollArea#inspectorScroll, QWidget#inspectorPage { background: $surface; }
QCheckBox { spacing: 7px; }
QScrollBar:vertical { background: $surface; width: 9px; margin: 0; }
QScrollBar::handle:vertical { background: $border; border-radius: 4px; min-height: 20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QSlider::groove:horizontal { height: 5px; background: $line; border-radius: 2px; }
QSlider::sub-page:horizontal { background: $primary; border-radius: 2px; }
QSlider::handle:horizontal { background: $strong; border: 2px solid $primary; width: 11px; margin: -5px 0; border-radius: 7px; }
QSlider:disabled::handle:horizontal { background: $border; }
QProgressBar { border: 0; background: $line; border-radius: 3px; }
QProgressBar::chunk { background: $primary; border-radius: 3px; }
QPlainTextEdit { background: $base; border: 1px solid $line; }
""")


def theme_colors() -> dict[str, str]:
    app = QApplication.instance()
    return THEMES.get(app.property("splatsTheme") if app else None, THEMES["dark"])


def apply_theme(app: QApplication, theme: str = "dark") -> None:
    colors = THEMES[theme]
    stylesheet = STYLE.substitute(colors)
    current = app.property("splatsTheme")
    if current == theme and app.styleSheet() == stylesheet:
        return
    if current is None:
        app.setStyle("Fusion")
    app.setProperty("splatsTheme", theme)
    palette = QPalette()
    roles = {
        "Window": "window", "WindowText": "text", "Base": "base", "AlternateBase": "surface",
        "Text": "text", "Button": "button", "ButtonText": "text", "Highlight": "highlight",
        "HighlightedText": "selected", "ToolTipBase": "raised", "ToolTipText": "strong",
        "PlaceholderText": "muted", "Light": "base" if theme == "light" else "border",
        "Midlight": "hover", "Mid": "line", "Dark": "strong_border" if theme == "light" else "base",
        "Shadow": "strong" if theme == "light" else "base", "Accent": "primary", "Link": "text",
    }
    for role, key in roles.items():
        palette.setColor(getattr(QPalette.ColorRole, role), QColor(colors[key]))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(colors["disabled"]))
    app.setPalette(palette)
    app.setStyleSheet(stylesheet)
