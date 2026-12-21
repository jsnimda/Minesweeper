"""Presentation shared by text buttons in the viewer toolbars."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProxyStyle, QSlider, QStyle, QWidget, QWidgetAction


class PredictionOpacityAction(QWidgetAction):
    valueChanged = Signal(int)

    def __init__(self, parent, value):
        super().__init__(parent)
        self.setText('Opacity')
        set_control_description(self, 'Adjust how strongly the prediction is blended with the source image')
        self.value = max(0, min(100, value))

    def createWidget(self, parent):
        control = QWidget(parent)
        layout = QHBoxLayout(control)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(4)
        label = QLabel(self.text(), control)
        slider = QSlider(Qt.Orientation.Horizontal, control)
        slider.setRange(0, 100)
        slider.setFixedWidth(72)
        slider.setAccessibleName('Prediction opacity')
        label.setBuddy(slider)
        readout = QLabel(control)
        readout.setMinimumWidth(readout.fontMetrics().horizontalAdvance('100%'))
        for widget in (control, label, slider, readout):
            set_control_description(widget, self.toolTip())
        layout.addWidget(label)
        layout.addWidget(slider)
        layout.addWidget(readout)
        slider.setValue(self.value)
        readout.setText(f'{self.value}%')
        slider.valueChanged.connect(self._set_value)
        slider.valueChanged.connect(lambda value: readout.setText(f'{value}%'))
        self.valueChanged.connect(slider.setValue)
        return control

    def _set_value(self, value):
        if value != self.value:
            self.value = value
            self.valueChanged.emit(value)


def style_text_button(button):
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
    button.setProperty('viewerTextButton', True)


class MacViewerTextStyle(QProxyStyle):
    """Keep macOS toolbar painting and use its normal pen for enabled labels."""

    def __init__(self, base_style):
        super().__init__(base_style)
        self.setObjectName(base_style)
        self._viewer_label = False

    def drawControl(self, element, option, painter, widget=None):
        previous = self._viewer_label
        state = QStyle.StateFlag
        self._viewer_label = (
            element == QStyle.ControlElement.CE_ToolButtonLabel
            and widget is not None
            and widget.property('viewerTextButton')
            and bool(option.state & state.State_Enabled)
            and bool(option.state & (state.State_On | state.State_Sunken))
        )
        try:
            super().drawControl(element, option, painter, widget)
        finally:
            self._viewer_label = previous

    def drawItemText(self, painter, rect, flags, palette, enabled, text,
                     textRole=QPalette.ColorRole.NoRole):
        # QMacStyle substitutes QMenu's HighlightedText for down toolbar labels.
        # NoRole keeps the painter pen, just as the native normal label does.
        if self._viewer_label and textRole == QPalette.ColorRole.HighlightedText:
            textRole = QPalette.ColorRole.NoRole
        super().drawItemText(painter, rect, flags, palette, enabled, text, textRole)


def set_control_description(control, description):
    control.setStatusTip(description)
    control.setToolTip(description)
