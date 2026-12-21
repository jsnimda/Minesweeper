from PySide6.QtGui import QColor, QImage, QPainter, QPalette
from PySide6.QtWidgets import QCommonStyle, QStyle, QStyleOptionToolButton, QToolButton

from recognition_lab.viewer.toolbar import MacViewerTextStyle, style_text_button


class ToolbarLabelStyle(QCommonStyle):
    """Model the macOS style's two text passes without a Cocoa paint device."""

    def drawControl(self, element, option, painter, widget=None):
        state = QStyle.StateFlag
        enabled = bool(option.state & state.State_Enabled)
        down = bool(option.state & (state.State_On | state.State_Sunken))
        if element == QStyle.ControlElement.CE_ToolButtonLabel:
            painter.save()
            shadow = QColor('black' if down or painter.pen().color().lightness() > 127 else 'white')
            shadow.setAlphaF(0.375)
            painter.setPen(shadow)
            painter.drawText(option.rect.translated(0, 1), 0, option.text)
            painter.restore()
        role = QPalette.ColorRole.HighlightedText if down else QPalette.ColorRole.NoRole
        self.proxy().drawItemText(painter, option.rect, 0, option.palette,
                                  enabled, option.text, role)


def test_enabled_down_viewer_labels_use_normal_native_label_pass(widget_parent):
    button = QToolButton(widget_parent)
    button.setText('Geometry')
    button.resize(110, 32)
    style_text_button(button)
    corrected = MacViewerTextStyle('macos')
    base_style = ToolbarLabelStyle()
    corrected.setBaseStyle(base_style)

    role = QPalette.ColorRole
    state = QStyle.StateFlag
    label = QStyle.ControlElement.CE_ToolButtonLabel
    option = QStyleOptionToolButton()
    button.initStyleOption(option)
    option.palette.setColor(QPalette.ColorGroup.Disabled, role.HighlightedText, QColor('#858585'))

    def paint(style, element, flags, foreground):
        option.state = flags
        option.palette.setCurrentColorGroup(
            QPalette.ColorGroup.Active if flags & state.State_Enabled else QPalette.ColorGroup.Disabled)
        image = QImage(button.size(), QImage.Format.Format_RGB32)
        image.fill(QColor('#909090'))
        with QPainter(image) as painter:
            painter.setPen(foreground)
            style.drawControl(element, option, painter, button)
        assert option.state == flags
        return image

    for normal in ('#202020', '#f0f0f0'):
        foreground = QColor(normal)
        # Use the same foreground in both native states so the first-pass
        # shadow can be detected independently of a foreground difference.
        option.palette.setColor(QPalette.ColorGroup.Active, role.HighlightedText, foreground)
        normal_label = paint(base_style, label, state.State_Enabled, foreground)
        down = state.State_Enabled | state.State_On
        if foreground.lightness() <= 127:
            assert paint(base_style, label, down, foreground) != normal_label
        option.palette.setColor(QPalette.ColorGroup.Active, role.HighlightedText, QColor('#24588a'))

        for flags in (state.State_On, state.State_Sunken, state.State_On | state.State_Sunken,
                      state.State_On | state.State_MouseOver, state.State_MouseOver, state.State_None):
            button.setProperty('viewerTextButton', True)
            assert paint(corrected, label, flags | state.State_Enabled, foreground) == normal_label
            assert paint(corrected, label, flags, foreground) == paint(base_style, label, flags, foreground)

            other = QStyle.ControlElement.CE_ToolBar
            assert paint(corrected, other, down, foreground) == paint(base_style, other, down, foreground)
            button.setProperty('viewerTextButton', False)
            assert paint(corrected, label, flags | state.State_Enabled, foreground) == paint(
                base_style, label, flags | state.State_Enabled, foreground)
