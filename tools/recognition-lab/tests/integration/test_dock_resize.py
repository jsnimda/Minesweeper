from threading import Event

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QToolButton
from recognition_lab import solver_controller as solver_module
from tests.integration.test_gameplay_workflow import game
from tests.integration.test_capture_continuation import window
from tests.support.operations import deliver


def resize_dock(app, window, dock, width):
    window.resizeDocks([dock], [width], Qt.Orientation.Horizontal)
    app.processEvents()
    assert abs(dock.width() - width) <= 2


@pytest.mark.parametrize('selected_width', [220, 720])
def test_solver_dock_resizes_through_analysis(app, game, monkeypatch, selected_width):
    window = game.window
    window.visualization_mode.setCurrentText('Manual')
    window.show()
    window.inspection_tabs.setCurrentWidget(window.solver_panel)
    app.processEvents()
    dock = window.inspection_dock
    resize_dock(app, window, dock, selected_width)
    gate = Event()
    original = solver_module._analyze_request
    def run(request, *args):
        assert gate.wait(5)
        return original(request, *args)
    monkeypatch.setattr(solver_module, '_analyze_request', run)
    try:
        window.solver_controller.run()
        app.processEvents()
        assert dock.width() == selected_width
        resize_dock(app, window, dock, 720 if selected_width == 220 else 220)
        resize_dock(app, window, dock, selected_width)
    finally:
        gate.set()
    deliver(app, window.operations)
    app.processEvents()
    assert dock.width() == selected_width
    # A completed probability analysis adds a long description to the viewer.
    assert 'probability' in window.content_label.text()
    resize_dock(app, window, dock, 250)
    resize_dock(app, window, dock, 750)
    window.solver_budget.setValue(window.solver_budget.value() + 1)
    app.processEvents()
    assert dock.width() == 750
    resize_dock(app, window, dock, 220)


def test_solver_text_wraps_and_other_docks_remain_resizable(app, game):
    window = game.window
    window.show()
    window.inspection_tabs.setCurrentWidget(window.solver_panel)
    app.processEvents()
    dashboard = window.solver_dashboard
    dashboard.update_summary(None, None, 'A long status ' + 'x' * 500,
                             ['a long readiness explanation ' + 'y' * 500], None)
    resize_dock(app, window, window.inspection_dock, 220)
    scroll = window.solver_panel
    assert scroll.horizontalScrollBar().maximum() == 0
    narrow = dashboard.fields['readiness'].width()
    resize_dock(app, window, window.inspection_dock, 650)
    assert dashboard.fields['readiness'].width() > narrow
    assert dashboard.fields['readiness'].wordWrap() and dashboard.status.wordWrap()
    assert scroll.horizontalScrollBar().maximum() == 0
    resize_dock(app, window, window.inspection_dock, 220)
    for index in range(window.inspection_tabs.count()):
        window.inspection_tabs.setCurrentIndex(index)
        resize_dock(app, window, window.inspection_dock, 220)
        resize_dock(app, window, window.inspection_dock, 650)
        resize_dock(app, window, window.inspection_dock, 220)
    resize_dock(app, window, window.explorer_dock, 650)
    resize_dock(app, window, window.explorer_dock, 220)


def test_inspector_tabs_allow_narrow_dock_with_native_overflow(app, window):
    window.show()
    tabs = window.inspector_pages
    assert tabs.usesScrollButtons()
    scroll_buttons = tabs.tabBar().findChildren(QToolButton, options=Qt.FindChildOption.FindDirectChildrenOnly)
    for index in range(tabs.count()):
        tabs.setCurrentIndex(index)
        resize_dock(app, window, window.inspection_dock, 220)
        assert any(button.isVisible() for button in scroll_buttons)
        resize_dock(app, window, window.inspection_dock, 650)


@pytest.mark.parametrize('width', [220, 650])
@pytest.mark.parametrize('available', [True, False])
def test_solver_summary_labels_have_visible_text_geometry(app, game, width, available):
    from PySide6.QtGui import QImage
    from PySide6.QtCore import QPoint

    window = game.window
    window.show()
    window.inspection_tabs.setCurrentWidget(window.solver_panel)
    app.processEvents()
    if not available:
        window.solver_controller.settings_changed()
    resize_dock(app, window, window.inspection_dock, width)
    dashboard = window.solver_dashboard
    scroll = window.solver_panel
    for key, label in dashboard.fields.items():
        scroll.ensureWidgetVisible(label)
        app.processEvents()
        assert label.text()
        assert label.width() >= label.fontMetrics().horizontalAdvance('—'), key
        required = label.fontMetrics().boundingRect(
            0, 0, label.contentsRect().width(), 100_000,
            int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft), label.text())
        assert label.contentsRect().height() >= required.height(), (key, label.size(), required)
        assert not label.visibleRegion().isEmpty(), key
        rendered = QImage(label.size(), QImage.Format.Format_ARGB32)
        rendered.fill(Qt.GlobalColor.transparent)
        label.render(rendered, QPoint())
        colors = {rendered.pixel(x, y) for y in range(rendered.height()) for x in range(rendered.width())}
        assert len(colors) > 1, key
        assert label.alignment() & Qt.AlignmentFlag.AlignLeft
        field_name = dashboard.layout().itemAt(1).layout().labelForField(label)
        assert field_name is not None and field_name.alignment() & Qt.AlignmentFlag.AlignLeft
    assert bool(dashboard.fields['counts'].text() != '—') == available
    assert scroll.horizontalScrollBar().maximum() == 0
