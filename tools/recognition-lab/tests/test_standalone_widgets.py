from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, Signal
from PySide6.QtGui import QKeyEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QWidget

from recognition_lab.viewer import desktop_overlay
from recognition_lab.viewer.desktop_overlay import Overlay, OverlayState
from recognition_lab.viewer.zoom_selector import ZoomSelector


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


class Viewer(QWidget):
    magnification_changed = Signal(float)

    def __init__(self):
        super().__init__()
        self.value = 1.0
        self.focus_reason = None

    def magnification(self):
        return self.value

    def set_magnification(self, value):
        self.value = value
        self.magnification_changed.emit(value)

    def setFocus(self, reason):
        self.focus_reason = reason


def test_zoom_selection_and_active_edit(app):
    viewer = Viewer()
    selector = ZoomSelector(viewer)
    viewer.set_magnification(2)
    assert selector.currentText() == '200%'
    selector.setEditText('125%')
    selector._edited('125%')
    viewer.set_magnification(3)
    assert selector.currentText() == '125%'
    selector.commit()
    assert viewer.value == 1.25 and selector.currentText() == '125%'
    selector.setEditText('invalid')
    selector._edited('invalid')
    selector.commit()
    assert viewer.value == 1.25 and selector.currentText() == '125%'
    selector.close()


def test_zoom_escape_and_wheel(app):
    viewer = Viewer()
    selector = ZoomSelector(viewer)
    selector.setEditText('300%')
    selector._edited('300%')
    shortcut = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    assert selector.event(shortcut) and shortcut.isAccepted()
    selector.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    assert not selector.dirty and selector.currentText() == '100%'
    assert viewer.focus_reason == Qt.FocusReason.OtherFocusReason
    wheel = QWheelEvent(QPointF(1, 1), QPointF(1, 1), QPoint(), QPoint(0, 120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    wheel.accept()
    selector.wheelEvent(wheel)
    assert not wheel.isAccepted() and viewer.value == 1
    selector.close()


def test_overlay_mapping_geometry_opacity_and_flags(app, monkeypatch):
    state = None
    overlay = Overlay(lambda: state)
    with pytest.raises(ValueError, match='no verified desktop mapping'):
        overlay.show_frame()
    state = OverlayState(None, None, {}, (), (400, 200), .6)
    with pytest.raises(ValueError, match='no verified desktop mapping'):
        overlay.show_frame()
    mapping = SimpleNamespace(origin_x=12.4, origin_y=25.6, logical_width=200.2, logical_height=100.7)
    state = OverlayState(mapping, None, {}, (), (400, 200), .6)
    opacity = []
    monkeypatch.setattr(overlay, 'setWindowOpacity', opacity.append)
    monkeypatch.setattr(overlay, 'show', lambda: None)
    monkeypatch.setattr(overlay, 'update', lambda: None)
    overlay.show_frame()
    assert overlay.geometry().getRect() == (12, 26, 200, 101)
    assert opacity == [.6]
    for flag in (Qt.WindowType.FramelessWindowHint, Qt.WindowType.WindowStaysOnTopHint,
                 Qt.WindowType.WindowTransparentForInput, Qt.WindowType.WindowDoesNotAcceptFocus):
        assert overlay.windowFlags() & flag
    assert overlay.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert overlay.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    overlay.close()


def test_overlay_rendering_scales_physical_pixels(app, monkeypatch):
    mapping = SimpleNamespace(pixel_width=400, pixel_height=200)
    image = SimpleNamespace(size=(400, 200))
    result = object()
    labels = ((0, '001'),)
    state = OverlayState(mapping, result, {'centers': True}, labels, image.size, .8)
    overlay = Overlay(lambda: state)
    overlay.resize(200, 100)
    monkeypatch.setattr(overlay, 'devicePixelRatioF', lambda: 2.0)
    calls = []
    canvas = SimpleNamespace(clear=lambda color: calls.append(('clear', color)),
                             scale=lambda x, y: calls.append(('scale', x, y)))
    surface = SimpleNamespace(getCanvas=lambda: canvas)
    monkeypatch.setattr(desktop_overlay.skia, 'Surface', lambda w, h: calls.append(('surface', w, h)) or surface)
    monkeypatch.setattr(desktop_overlay, 'draw', lambda *args, **kwargs: calls.append(('draw', args, kwargs)))
    pixmap = SimpleNamespace(setDevicePixelRatio=lambda value: calls.append(('dpr', value)))
    monkeypatch.setattr(desktop_overlay, 'surface_pixmap', lambda value: pixmap)
    monkeypatch.setattr(desktop_overlay, 'QPainter', lambda widget: SimpleNamespace(drawPixmap=lambda *args: calls.append(('pixmap', *args))))
    overlay.paintEvent(None)
    assert ('surface', 400, 200) in calls and ('scale', 1.0, 1.0) in calls
    assert ('draw', (canvas, result, {'centers': True}), {'numeric_labels': labels, 'image_size': image.size}) in calls
    assert ('dpr', 2.0) in calls and ('pixmap', 0, 0, pixmap) in calls
    calls.clear()
    result = object()
    state = OverlayState(mapping, result, {'numeric': False}, (), image.size, .4)
    monkeypatch.setattr(overlay, 'devicePixelRatioF', lambda: 1.25)
    overlay.paintEvent(None)
    assert ('surface', 250, 125) in calls and ('scale', .625, .625) in calls
    assert ('draw', (canvas, result, {'numeric': False}), {'numeric_labels': (), 'image_size': image.size}) in calls
    assert ('dpr', 1.25) in calls
    state = None
    calls.clear()
    overlay.paintEvent(None)
    assert not calls
    overlay.close()
