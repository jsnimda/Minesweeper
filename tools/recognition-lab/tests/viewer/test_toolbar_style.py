from PySide6.QtGui import QColor, QImage, QPainter, QPalette
from PySide6.QtWidgets import QStyle, QStyleOptionToolButton, QToolButton

from recognition_lab.viewer.toolbar import style_text_button


def test_text_button_uses_paired_palette_colors_in_all_states(widget_parent):
    button = QToolButton(widget_parent)
    button.setText('Geometry')
    button.resize(100, 30)
    style_text_button(button)
    button.ensurePolished()

    role = QPalette.ColorRole
    state = QStyle.StateFlag
    for background, foreground, highlight, highlighted_text, disabled_text, disabled_checked in (
        ('#efefef', '#202020', '#24588a', '#ffffff', '#858585', '#bcc9d5'),
        ('#454545', '#f0f0f0', '#b5d6ff', '#171717', '#888888', '#616973'),
    ):
        palette = QPalette(widget_parent.palette())
        palette.setColor(role.Button, QColor(background))
        palette.setColor(role.ButtonText, QColor(foreground))
        palette.setColor(role.Highlight, QColor(highlight))
        palette.setColor(role.HighlightedText, QColor(highlighted_text))
        palette.setColor(QPalette.ColorGroup.Disabled, role.ButtonText, QColor(disabled_text))
        widget_parent.setPalette(palette)

        for flags, panel, text in (
            (state.State_Enabled, background, foreground),
            (state.State_Enabled | state.State_MouseOver, background, foreground),
            (state.State_Enabled | state.State_Sunken, highlight, highlighted_text),
            (state.State_Enabled | state.State_On, highlight, highlighted_text),
            (state.State_Enabled | state.State_MouseOver | state.State_On, highlight, highlighted_text),
            (state.State_None, background, disabled_text),
            (state.State_On, disabled_checked, disabled_text),
        ):
            option = QStyleOptionToolButton()
            button.initStyleOption(option)
            option.state = flags
            option.palette.setCurrentColorGroup(
                QPalette.ColorGroup.Active if flags & state.State_Enabled else QPalette.ColorGroup.Disabled
            )
            image = QImage(button.size(), QImage.Format.Format_RGB32)
            image.fill(QColor('#ff00ff'))
            with QPainter(image) as painter:
                button.style().drawComplexControl(QStyle.ComplexControl.CC_ToolButton, option, painter, button)
            assert image.pixelColor(6, image.height() // 2) == QColor(panel)
            assert QColor(text).rgb() in {
                image.pixel(x, y)
                for y in range(5, image.height() - 5)
                for x in range(15, image.width() - 15)
            }
