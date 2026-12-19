import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QLineEdit, QScrollArea, QStyle,
                               QStyleOptionSpinBox, QVBoxLayout, QWidget)

from recognition_lab.wheel_safe import WheelSafeComboBox, WheelSafeDoubleSpinBox, WheelSafeSpinBox

TYPES = [WheelSafeSpinBox, WheelSafeDoubleSpinBox, WheelSafeComboBox]


def wheel(widget, delta, routed=False):
    pos = widget.rect().center()
    global_pos = widget.mapToGlobal(pos)
    local_pos = widget.window().mapFromGlobal(global_pos) if routed else pos
    event = QWheelEvent(QPointF(local_pos), QPointF(global_pos), QPoint(),
                        QPoint(0, delta), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    if routed:
        QTest.wheelEvent(widget.window().windowHandle(), local_pos, QPoint(0, delta))
    else:
        QApplication.sendEvent(widget, event)
    return event


def prepare(widget):
    if isinstance(widget, WheelSafeComboBox):
        widget.addItems(['one', 'two', 'three'])
        widget.setCurrentIndex(1)
        return widget.currentIndex, widget.currentIndexChanged
    widget.setRange(0, 100)
    widget.setValue(50)
    return widget.value, widget.valueChanged


def focus(app, window, widget, alternate, focused):
    window.show()
    window.activateWindow()
    (widget if focused else alternate).setFocus()
    app.processEvents()
    assert widget.hasFocus() == focused
    assert (widget if focused else alternate).hasFocus()


@pytest.mark.parametrize('widget_type', TYPES)
@pytest.mark.parametrize('focused', [False, True])
@pytest.mark.parametrize('delta', [-120, 120])
def test_wheel_does_not_change_configuration(app, widget_type, focused, delta):
    parent = QWidget()
    layout = QVBoxLayout(parent)
    widget, alternate = widget_type(), QLineEdit()
    layout.addWidget(widget); layout.addWidget(alternate)
    value, signal = prepare(widget)
    before = value()
    changes = []
    signal.connect(changes.append)
    focus(app, parent, widget, alternate, focused)
    event = wheel(widget, delta)
    assert not event.isAccepted()
    assert value() == before
    assert not changes
    parent.close()


@pytest.mark.parametrize('widget_type', TYPES)
@pytest.mark.parametrize('focused', [False, True])
@pytest.mark.parametrize('delta', [-120, 120])
def test_scroll_propagates(app, widget_type, focused, delta):
    window = QWidget()
    outer = QVBoxLayout(window)
    alternate = QLineEdit()
    outer.addWidget(alternate)
    scroll = QScrollArea(); scroll.setWidgetResizable(True)
    outer.addWidget(scroll)
    content = QWidget(); layout = QVBoxLayout(content)
    widget = widget_type(); value, _ = prepare(widget)
    assert widget.focusPolicy() == Qt.FocusPolicy.StrongFocus
    layout.addSpacing(350); layout.addWidget(widget); layout.addSpacing(350)
    scroll.setWidget(content)
    window.resize(300, 180)
    focus(app, window, widget, alternate, focused)
    bar = scroll.verticalScrollBar()
    assert bar.maximum() > 100
    bar.setValue(bar.maximum() // 2)
    before = bar.value()
    old_value = value()
    expected_focus = widget if focused else alternate
    wheel(widget, delta, routed=True)
    app.processEvents()
    assert expected_focus.hasFocus()
    assert value() == old_value
    assert (bar.value() - before) * delta < 0
    window.close()


@pytest.mark.parametrize('widget_type', [WheelSafeSpinBox, WheelSafeDoubleSpinBox])
def test_spin_keyboard_and_buttons(app, widget_type):
    widget = widget_type(); widget.setRange(0, 100); widget.setValue(50)
    widget.show(); widget.setFocus(); app.processEvents()
    QTest.keyClick(widget, Qt.Key.Key_Up)
    assert widget.value() == 51
    QTest.keyClick(widget, Qt.Key.Key_Down)
    assert widget.value() == 50
    option = QStyleOptionSpinBox(); widget.initStyleOption(option)
    rect = widget.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option,
                                         QStyle.SubControl.SC_SpinBoxUp, widget)
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=rect.center())
    assert widget.value() == 51
    widget.close()


def test_combo_selection_keyboard_and_popup_scroll(app):
    combo = WheelSafeComboBox(); combo.addItems([str(i) for i in range(60)])
    combo.setMaxVisibleItems(6); combo.show(); combo.setFocus(); app.processEvents()
    combo.setCurrentIndex(10)
    assert combo.currentIndex() == 10
    QTest.keyClick(combo, Qt.Key.Key_Down)
    assert combo.currentIndex() == 11
    combo.showPopup(); app.processEvents()
    view = combo.view(); bar = view.verticalScrollBar()
    assert view.isVisible() and bar.maximum() > bar.minimum()
    bar.setValue((bar.minimum() + bar.maximum()) // 2)
    before = bar.value()
    wheel(view.viewport(), -120)
    assert bar.value() > before
    combo.hidePopup(); combo.close()


@pytest.mark.parametrize('page', ['configuration', 'preferences'])
@pytest.mark.parametrize('focused', [False, True])
@pytest.mark.parametrize('delta', [-120, 120])
def test_real_page_scrolls_over_input(app, isolate_window_project_root, page, focused, delta):
    from recognition_lab.app.main_window import MainWindow
    from recognition_lab.app.preferences import PreferencesDialog, DEFAULTS

    window = MainWindow()
    dialog = window.configuration_dialog if page == 'configuration' else PreferencesDialog(DEFAULTS, window)
    try:
        dialog.resize(500, 220)
        dialog.categories.setCurrentRow(1 if page == 'configuration' else 2)
        widget = window.model_controls.batch_size if page == 'configuration' else dialog.sampling_upsampling
        dialog.show(); dialog.activateWindow(); app.processEvents()
        scroll = dialog.pages.currentWidget()
        bar = scroll.verticalScrollBar()
        assert bar.maximum() > 0
        scroll.ensureWidgetVisible(widget, 0, 0)
        app.processEvents()
        # Center the chosen input in the viewport, leaving room in both directions.
        y = widget.mapTo(scroll.widget(), widget.rect().center()).y()
        bar.setValue(max(1, min(bar.maximum() - 1, y - scroll.viewport().height() // 2)))
        app.processEvents()
        assert 0 < bar.value() < bar.maximum()
        assert scroll.viewport().rect().contains(widget.mapTo(scroll.viewport(), widget.rect().center()))
        (widget if focused else dialog.categories).setFocus()
        app.processEvents()
        assert widget.hasFocus() == focused
        before = bar.value()
        wheel(widget, delta, routed=True)
        assert (bar.value() - before) * delta < 0
    finally:
        dialog.close(); window.close(); app.processEvents()


@pytest.mark.parametrize('widget_type', TYPES)
def test_click_and_tab_focus(app, widget_type):
    window = QWidget()
    layout = QVBoxLayout(window)
    before, widget, after = QLineEdit(), widget_type(window), QLineEdit()
    prepare(widget)
    for item in (before, widget, after):
        layout.addWidget(item)
    window.setTabOrder(before, widget)
    window.setTabOrder(widget, after)
    focus(app, window, widget, before, False)
    # Click the text area, away from the spin buttons.
    QTest.mouseClick(window.windowHandle(), Qt.MouseButton.LeftButton,
                     pos=widget.mapTo(window, QPoint(5, widget.height() // 2)))
    app.processEvents()
    if isinstance(widget, WheelSafeComboBox):
        assert widget.view().isVisible()
        assert not before.hasFocus()
        widget.hidePopup()
        window.activateWindow()
        app.processEvents()
    else:
        assert widget.hasFocus()
    before.setFocus(); app.processEvents()
    QTest.keyClick(before, Qt.Key.Key_Tab)
    assert widget.hasFocus()
    QTest.keyClick(widget, Qt.Key.Key_Tab)
    assert after.hasFocus()
    QTest.keyClick(after, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
    assert widget.hasFocus()
    QTest.keyClick(widget, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
    assert before.hasFocus()
    window.close()
