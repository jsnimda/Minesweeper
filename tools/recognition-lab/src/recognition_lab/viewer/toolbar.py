"""Presentation shared by text buttons in the viewer toolbars."""
from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QMenu, QProxyStyle, QSizePolicy, QSlider, QStyle,
                               QStyleOptionToolButton, QToolButton, QWidget, QWidgetAction)


class OpacityPresetButton(QToolButton):
    @Slot(int)
    def display_value(self, value):
        self.setText(f'{value}%')


class EvidenceOpacityAction(QWidgetAction):
    valueChanged = Signal(int)
    _displayValueChanged = Signal(int)

    def __init__(self, parent, value):
        super().__init__(parent)
        self.setText('Opacity')
        set_control_description(self, 'Adjust how strongly Geometry evidence is blended with the underlying image')
        self.value = max(0, min(100, value))

    def createWidget(self, parent):
        control = QWidget(parent)
        control.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        layout = QHBoxLayout(control)
        layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(4)
        label = QLabel(self.text(), control)
        slider = QSlider(Qt.Orientation.Horizontal, control)
        slider.setRange(0, 100)
        slider.setFixedWidth(72)
        slider.setAccessibleName('Evidence opacity')
        slider.setAccessibleDescription(self.toolTip())
        label.setBuddy(slider)
        presets = OpacityPresetButton(control)
        presets.setAccessibleName('Evidence opacity presets')
        presets.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(presets)
        for value in (0, 25, 50, 75, 100):
            choice = menu.addAction(f'{value}%')
            choice.triggered.connect(lambda checked=False, value=value: self._edit_value(value))
        presets.setMenu(menu)
        presets.setText('100%')
        presets.setFixedWidth(presets.sizeHint().width())
        for widget in (control, label, slider, presets):
            set_control_description(widget, self.toolTip())
        layout.addWidget(label)
        layout.addWidget(slider)
        layout.addWidget(presets)

        slider.setValue(self.value)
        presets.setText(f'{self.value}%')
        slider.valueChanged.connect(self._edit_value)
        self._displayValueChanged.connect(slider.setValue)
        self._displayValueChanged.connect(presets.display_value)
        return control

    def set_value(self, value):
        if self.value != value:
            self.value = value
            self._displayValueChanged.emit(value)

    def _edit_value(self, value):
        if self.value != value:
            self.set_value(value)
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
