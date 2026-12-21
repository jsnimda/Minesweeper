"""Presentation shared by text buttons in the viewer toolbars."""
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QColor, QPalette


def style_text_button(button):
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
    text_style = _TextButtonStyle(button)
    palette_source = button.parentWidget()
    palette_source.installEventFilter(text_style)
    text_style.apply(palette_source.palette())


class _TextButtonStyle(QObject):
    def eventFilter(self, palette_source, event):
        if event.type() == QEvent.Type.PaletteChange:
            self.apply(palette_source.palette())
        return False

    def apply(self, palette):
        # Qt can cache palette() values in a stylesheet across appearance changes.
        # Read the inherited palette so the stylesheet's own colors never feed back.
        role = QPalette.ColorRole
        background = palette.color(role.Button)
        foreground = palette.color(role.ButtonText).name()
        border = palette.color(role.Mid).name()
        highlight = palette.color(role.Highlight)
        highlighted_text = palette.color(role.HighlightedText).name()
        disabled_text = palette.color(QPalette.ColorGroup.Disabled, role.ButtonText).name()
        disabled_checked = QColor.fromRgb(*(
            (3 * base + accent) // 4
            for base, accent in zip(background.getRgb()[:3], highlight.getRgb()[:3])
        )).name()
        # Draw the panel and label as a pair, bypassing native state painting.
        stylesheet = f"""
        QToolButton {{
            color: {foreground};
            background: {background.name()};
            border: 1px solid transparent;
            border-radius: 4px;
            padding: 2px 4px;
        }}
        QToolButton:enabled:hover, QToolButton:enabled:focus {{
            border-color: {border};
        }}
        QToolButton:enabled:checked, QToolButton:enabled:pressed {{
            background: {highlight.name()};
            color: {highlighted_text};
        }}
        QToolButton:enabled:pressed {{ border-color: {highlighted_text}; }}
        QToolButton:disabled {{ color: {disabled_text}; }}
        QToolButton:disabled:checked {{
            background: {disabled_checked};
            border-color: {border};
        }}
        """
        button = self.parent()
        if button.styleSheet() != stylesheet:
            button.setStyleSheet(stylesheet)


def set_control_description(control, description):
    control.setStatusTip(description)
    control.setToolTip(description)
