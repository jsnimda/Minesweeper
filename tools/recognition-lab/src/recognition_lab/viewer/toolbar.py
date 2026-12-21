"""Presentation shared by text buttons in the viewer toolbars."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QProxyStyle, QSlider, QStyle,
                               QStyleOptionToolButton, QWidget, QWidgetAction)


class EvidenceOpacityAction(QWidgetAction):
    valueChanged = Signal(int)

    def __init__(self, parent, value):
        super().__init__(parent)
        self.setText('Opacity')
        set_control_description(self, 'Adjust how strongly Geometry evidence is blended with the underlying image')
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
        slider.setAccessibleName('Evidence opacity')
        slider.setAccessibleDescription(self.toolTip())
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
    """Use the normal macOS label rendering in every enabled viewer state."""

    def __init__(self, base_style):
        super().__init__(base_style)
        self.setObjectName(base_style)

    def drawControl(self, element, option, painter, widget=None):
        state = QStyle.StateFlag
        down = state.State_On | state.State_Sunken
        if (element == QStyle.ControlElement.CE_ToolButtonLabel
                and widget is not None
                and widget.property('viewerTextButton')
                and option.state & state.State_Enabled
                and option.state & down):
            # QMacStyle draws the down-state shadow directly on the painter,
            # before drawItemText. Use its normal label path only for this pass.
            option = QStyleOptionToolButton(option)
            option.state &= ~down
        super().drawControl(element, option, painter, widget)


def set_control_description(control, description):
    control.setStatusTip(description)
    control.setToolTip(description)
