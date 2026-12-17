from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from recognition_lab.capture import region_selection as selection


def test_drag_in_reverse_and_clamp(app):
    dialog = selection.RegionSelection(app.primaryScreen())
    dialog.resize(100, 80)
    QTest.mousePress(dialog, Qt.MouseButton.LeftButton, pos=QPoint(80, 60))
    QTest.mouseMove(dialog, QPoint(10, 15))
    assert dialog._rectangle() == (10, 15, 70, 45)
    QTest.mouseRelease(dialog, Qt.MouseButton.LeftButton, pos=QPoint(10, 15))
    assert dialog.region == (10, 15, 70, 45)
    assert dialog.result() == dialog.DialogCode.Accepted
    event = SimpleNamespace(position=lambda: SimpleNamespace(toPoint=lambda: QPoint(-10, 100)))
    assert dialog._point(event) == QPoint(0, 80)


def test_escape_cancels(app):
    dialog = selection.RegionSelection(app.primaryScreen())
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    assert dialog.region is None
    assert dialog.result() == dialog.DialogCode.Rejected


def test_monitor_mapping_requires_unique_exact_match(app, monkeypatch):
    screen = app.primaryScreen()
    geo = screen.geometry()
    monitor = dict(left=geo.x(), top=geo.y(), width=geo.width(), height=geo.height())
    assert selection.screen_for_monitor('MSS', monitor) is screen
    monkeypatch.setattr(selection.QGuiApplication, 'screens', lambda: [screen, screen])
    with pytest.raises(ValueError, match='unique'):
        selection.screen_for_monitor('MSS', monitor)


def test_qt_monitor_rejects_duplicate_screen_geometry(app, monkeypatch):
    screen = app.primaryScreen()
    duplicate = SimpleNamespace(geometry=screen.geometry)
    monkeypatch.setattr(selection.QGuiApplication, 'screens', lambda: [screen, duplicate])
    with pytest.raises(ValueError, match='unique'):
        selection.screen_for_monitor('Qt', screen)
