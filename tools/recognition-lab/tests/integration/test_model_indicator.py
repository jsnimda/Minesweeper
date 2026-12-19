from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QFont, QIcon, QPalette, QColor
from PySide6.QtTest import QTest

from recognition_lab.app.icons import icon

from recognition_lab.app.main_window import MainWindow
from recognition_lab.models.configuration import PreparationFailure
from recognition_lab.models.preparation import preparation_request_key


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def test_indicator_configuration_failures_and_resolution(app, monkeypatch):
    window = MainWindow()
    controller = window.lifecycle_controller
    for key in ('yolo', 'phase', 'cell', 'numeric'):
        window.model_controls.checkpoint_field(key).setText('')
    assert window.model_indicator() == ('#d38a00', 'No models configured', 'Models not configured')
    action = window.actions['configuration']
    assert 'No models configured' in action.toolTip()

    window.model_controls.checkpoint_field('yolo').setText('custom_detection.pt')
    assert window.model_indicator() == (None, 'Configured models not loaded', '')
    assert window.pipeline.yolo is None
    assert window.model_indicator()[0] is None

    controller.record_failure('yolo', 'error detail')
    assert window.model_indicator() == ('#dc3545', 'Loading failed: detection', 'Model loading failed')
    assert 'error detail' not in action.toolTip()
    window.model_controls.checkpoint_field('phase').setText('custom_geometry.pt')
    request = preparation_request_key(window.pipeline, 'phase', window.settings())
    window.pipeline.preparation.record_failure('phase', PreparationFailure(request, None, 'detail'))
    controller.update_loaded()
    assert window.model_indicator()[0] == '#dc3545'
    window.model_controls.checkpoint_field('yolo').setText('replacement.pt')
    assert window.model_indicator() == ('#d38a00', 'Warm-up failed: geometry', 'Model warm-up failed')
    assert window.model_status_text.text() == 'Model warm-up failed'
    window.pipeline.preparation.clear_failure('phase')
    controller.update_loaded()
    assert window.model_indicator()[0] is None
    window.model_controls.checkpoint_field('phase').setText('')
    assert window.model_indicator()[0] is None


def test_indicator_refresh_and_tooltip_preference(app):
    window = MainWindow()
    for key in ('yolo', 'phase', 'cell', 'numeric'):
        window.model_controls.checkpoint_field(key).setText('')
    action = window.actions['configuration']
    button = window.configuration_button
    chip = window.model_status_chip
    assert not chip.isHidden()
    assert 'No models configured' in action.toolTip()
    assert window.model_status_text.text() == 'Models not configured'
    assert button.accessibleDescription() == 'No models configured'
    assert action.icon().pixmap(QSize(36, 36)).toImage() == icon('settings-2', app.palette()).pixmap(QSize(36, 36)).toImage()
    warning = window.model_status_icon.pixmap().toImage()
    original_palette = app.palette()
    try:
        palette = QPalette(original_palette)
        palette.setColor(QPalette.ColorRole.ButtonText, QColor('white'))
        palette.setColor(QPalette.ColorRole.Button, QColor('black'))
        palette.setColor(QPalette.ColorRole.Window, QColor('black'))
        app.setPalette(palette)
        window.update_action_icons()
        assert not chip.isHidden()
        assert 'rgba(69, 57, 28, 179)' in chip.styleSheet()
        assert '#FFD666' in window.model_status_text.styleSheet()
        assert window.model_status_icon.pixmap().toImage() != warning
    finally:
        app.setPalette(original_palette)
    event = QEvent(QEvent.Type.ToolTip)
    assert not window.eventFilter(button, event)
    window.preferences_controller.values['tooltips'] = False
    assert window.eventFilter(button, event)


def test_indicator_visibility_modes_and_navigation(app, monkeypatch):
    window = MainWindow()
    for key in ('yolo', 'phase', 'cell', 'numeric'):
        window.model_controls.checkpoint_field(key).setText('')
    button = window.configuration_button
    chip = window.model_status_chip
    assert button is window.bar.widgetForAction(window.actions['configuration'])
    assert window.actions['configuration'] in window.bar.actions()
    assert button.defaultAction() is window.actions['configuration']
    assert button.autoRaise()
    assert chip.parentWidget() is button
    assert chip.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert chip.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert not chip.isHidden()
    warning = window.model_status_icon.pixmap().toImage()
    for style in (Qt.ToolButtonStyle.ToolButtonIconOnly, Qt.ToolButtonStyle.ToolButtonTextOnly,
                  Qt.ToolButtonStyle.ToolButtonTextBesideIcon):
        window.bar.setToolButtonStyle(style)
        assert button.toolButtonStyle() == style
        assert window.model_status_text.text() == 'Models not configured'
        assert not window.model_status_icon.pixmap().isNull()
    calls = []
    monkeypatch.setattr(window.configuration_dialog, 'show', lambda: calls.append(True))
    monkeypatch.setattr(window.configuration_dialog, 'raise_', lambda: None)
    monkeypatch.setattr(window.configuration_dialog, 'activateWindow', lambda: None)
    button.resize(button.sizeHint())
    button.layout().activate()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton, pos=chip.geometry().center())
    QTest.keyClick(button, Qt.Key.Key_Space)
    assert calls == [True, True]
    assert window.configuration_dialog.categories.currentItem().text() == 'Recognition'
    visible_width = button.sizeHint().width()
    window.model_controls.checkpoint_field('yolo').setText('custom_detection.pt')
    assert chip.isHidden()
    assert button.styleSheet() == ''
    assert button.sizeHint().width() < visible_width
    window.configuration_dialog.categories.setCurrentRow(0)
    button.click()
    assert window.configuration_dialog.categories.currentRow() == 0
    window.lifecycle_controller.record_failure('yolo', 'failed')
    assert not chip.isHidden()
    assert 'Loading failed: detection' in button.toolTip()
    assert window.model_status_text.text() == 'Model loading failed'
    assert button.accessibleDescription() == 'Loading failed: detection'
    assert window.model_status_icon.pixmap().toImage() != warning
    window.model_controls.checkpoint_field('yolo').setText('replacement.pt')
    assert chip.isHidden()


def test_loading_suppresses_old_failures_until_finished(app, monkeypatch):
    window = MainWindow()
    for key in ('yolo', 'phase', 'cell', 'numeric'):
        window.model_controls.checkpoint_field(key).setText('')
    window.model_controls.checkpoint_field('yolo').setText('custom_detection.pt')
    window.model_controls.checkpoint_field('phase').setText('custom_geometry.pt')
    window.lifecycle_controller.failures.update(yolo='old', phase='old')
    window.operations.operation = SimpleNamespace(label='yolo model load')
    assert window.model_indicator() == ('#dc3545', 'Loading failed: geometry', 'Model loading failed')
    window.operations.operation = SimpleNamespace(label='load all models')
    assert window.model_indicator() == (None, 'Models loading', '')
    window.operations.operation = SimpleNamespace(label='yolo model diagnostics')
    assert window.model_indicator() == ('#dc3545', 'Loading failed: detection, geometry', 'Model loading failed')
    window.operations.operation = None
    assert window.model_indicator() == ('#dc3545', 'Loading failed: detection, geometry', 'Model loading failed')


def test_loaded_and_partial_status(app):
    window = MainWindow()
    for key in ('yolo', 'phase', 'cell', 'numeric'):
        window.model_controls.checkpoint_field(key).setText('')
    window.model_controls.checkpoint_field('yolo').setText('custom_detection.pt')
    window.model_controls.checkpoint_field('phase').setText('custom_geometry.pt')
    window.pipeline.yolo = object()
    window.pipeline.yolo_path = window.configuration_controller.configured_path('yolo')
    window.lifecycle_controller.update_loaded()
    assert window.model_indicator() == (None, '1/2 configured models loaded', '')
    window.pipeline.phase = object()
    window.pipeline.phase_path = window.configuration_controller.configured_path('phase')
    window.lifecycle_controller.update_loaded()
    assert window.model_indicator() == (None, 'Configured models loaded', '')
    window.model_controls.checkpoint_field('phase').setText('other.pt')
    assert window.model_indicator() == (None, '1/2 configured models loaded', '')
    window.pipeline.yolo = None
    window.pipeline.phase = None


@pytest.mark.parametrize(('dark', 'failure', 'background', 'foreground'), [
    (False, False, '#FFF3CD', '#795500'),
    (True, False, '#45391C', '#FFD666'),
    (False, True, '#FCE8E8', '#B42332'),
    (True, True, '#49252B', '#FF9AA5'),
])
def test_chip_palette(app, dark, failure, background, foreground):
    window = MainWindow()
    for key in ('yolo', 'phase', 'cell', 'numeric'):
        window.model_controls.checkpoint_field(key).setText('')
    if failure:
        window.model_controls.checkpoint_field('yolo').setText('custom_detection.pt')
        window.lifecycle_controller.record_failure('yolo', 'error')
    original = app.palette()
    try:
        palette = QPalette(original)
        palette.setColor(QPalette.ColorRole.Window, QColor('black' if dark else 'white'))
        app.setPalette(palette)
        window.update_action_icons()
        color = QColor(background)
        assert f'rgba({color.red()}, {color.green()}, {color.blue()}, 179)' in window.model_status_chip.styleSheet()
        assert foreground in window.model_status_text.styleSheet()
        icon_palette = QPalette(app.palette())
        icon_palette.setColor(QPalette.ColorGroup.Active, QPalette.ColorRole.ButtonText, QColor(foreground))
        name = 'circle-alert' if failure else 'triangle-alert'
        actual = window.model_status_icon.pixmap().toImage()
        assert actual == icon(name, icon_palette).pixmap(window.model_status_icon.pixmap().size()).toImage()
        assert actual.pixelColor(0, 0).alpha() == 0
        assert ':hover' not in window.model_status_chip.styleSheet()
        assert ':pressed' not in window.model_status_chip.styleSheet()
        assert ':focus' not in window.model_status_chip.styleSheet()
    finally:
        app.setPalette(original)


def test_chip_proportions_follow_toolbar_metrics(app):
    window = MainWindow()
    for key in ('yolo', 'phase', 'cell', 'numeric'):
        window.model_controls.checkpoint_field(key).setText('')
    button, chip = window.configuration_button, window.model_status_chip
    for style in (Qt.ToolButtonStyle.ToolButtonIconOnly, Qt.ToolButtonStyle.ToolButtonTextOnly,
                  Qt.ToolButtonStyle.ToolButtonTextBesideIcon):
        window.bar.setToolButtonStyle(style)
        button.resize(button.sizeHint())
        button.layout().activate()
        assert window.model_status_text.font().family() == button.font().family()
        assert window.model_status_text.font().pointSizeF() == pytest.approx(button.font().pointSizeF() * 0.9)
        assert window.model_status_text.font().weight() == QFont.Weight.Normal
        assert window.model_status_icon.pixmap().deviceIndependentSize().width() == round(button.iconSize().width() * 0.75)
        assert button.rect().contains(chip.geometry())
        assert button.styleSheet() == f'QToolButton {{ padding-right: {chip.sizeHint().width()}px; }}'
        assert abs(chip.geometry().center().y() - button.rect().center().y()) <= 1
        assert chip.geometry().top() >= 0
        assert chip.layout().contentsMargins().top() == 1
        assert chip.layout().contentsMargins().left() == 5
        assert chip.layout().spacing() == 3
        assert 'border-radius: 4px' in chip.styleSheet()
    window.bar.setIconSize(QSize(24, 24))
    assert window.model_status_icon.pixmap().deviceIndependentSize().width() == round(24 * 0.75)
    font = button.font()
    font.setPointSize(font.pointSize() + 2)
    button.setFont(font)
    app.processEvents()
    assert window.model_status_text.font().pointSizeF() == pytest.approx(button.font().pointSizeF() * 0.9)
    font.setPixelSize(20)
    font.setWeight(QFont.Weight.Bold)
    button.setFont(font)
    app.processEvents()
    assert window.model_status_text.font().pixelSize() == 18
    assert window.model_status_text.font().weight() == QFont.Weight.Normal
    window.lifecycle_controller.record_failure('yolo', 'ignored')
    window.model_controls.checkpoint_field('yolo').setText('model.pt')
    window.lifecycle_controller.record_failure('yolo', 'failed')
    button.resize(button.sizeHint())
    button.layout().activate()
    assert button.rect().contains(chip.geometry())
