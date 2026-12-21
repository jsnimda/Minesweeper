from PySide6.QtGui import QColor, QImage, QPainter, QPalette
from PySide6.QtWidgets import QCommonStyle, QStyle, QStyleOptionToolButton, QToolButton

from recognition_lab.viewer.toolbar import MacViewerTextStyle, style_text_button


class ToolbarLabelStyle(QCommonStyle):
    """Exercise the macOS style's label callback without a Cocoa paint device."""

    def drawControl(self, element, option, painter, widget=None):
        state = QStyle.StateFlag
        enabled = bool(option.state & state.State_Enabled)
        down = bool(option.state & (state.State_On | state.State_Sunken))
        role = QPalette.ColorRole.HighlightedText if down else QPalette.ColorRole.NoRole
        self.proxy().drawItemText(painter, option.rect, 0, option.palette,
                                  enabled, option.text, role)


def test_viewer_text_correction_is_limited_to_enabled_down_labels(widget_parent):
    button = QToolButton(widget_parent)
    button.setText('Geometry')
    button.resize(110, 32)
    style_text_button(button)
    corrected = MacViewerTextStyle('macos')
    base_style = ToolbarLabelStyle()
    corrected.setBaseStyle(base_style)

    role = QPalette.ColorRole
    state = QStyle.StateFlag
    element = QStyle.ControlElement.CE_ToolButtonLabel
    option = QStyleOptionToolButton()
    button.initStyleOption(option)
    disabled = QColor('#858585')
    option.palette.setColor(QPalette.ColorGroup.Disabled, role.HighlightedText, disabled)

    for normal, highlighted in (('#202020', '#ffffff'), ('#f0f0f0', '#171717')):
        foreground = QColor(normal)
        accent_text = QColor(highlighted)
        option.palette.setColor(QPalette.ColorGroup.Active, role.HighlightedText, accent_text)
        for flags, marked, expected in (
            (state.State_Enabled, True, foreground),
            (state.State_Enabled | state.State_MouseOver, True, foreground),
            (state.State_Enabled | state.State_On, True, foreground),
            (state.State_Enabled | state.State_Sunken, True, foreground),
            (state.State_Enabled | state.State_On, False, accent_text),
            (state.State_On, True, disabled),
            (state.State_Sunken, True, disabled),
        ):
            button.setProperty('viewerTextButton', marked)
            option.state = flags
            option.palette.setCurrentColorGroup(
                QPalette.ColorGroup.Active if flags & state.State_Enabled else QPalette.ColorGroup.Disabled)
            image = QImage(button.size(), QImage.Format.Format_RGB32)
            image.fill(QColor('#909090'))
            with QPainter(image) as painter:
                painter.setPen(foreground)
                corrected.drawControl(element, option, painter, button)
            assert expected.rgb() in {
                image.pixel(x, y) for y in range(image.height()) for x in range(image.width())
            }
