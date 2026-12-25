from threading import Event

import pytest
from PySide6.QtCore import Qt
from recognition_lab import solver_controller as solver_module
from tests.integration.test_gameplay_workflow import game
from tests.integration.test_capture_continuation import initialized, window
from tests.support.operations import deliver


def resize_dock(app, window, dock, width):
    window.resizeDocks([dock], [width], Qt.Orientation.Horizontal)
    app.processEvents()
    assert abs(dock.width() - width) <= 2


@pytest.mark.parametrize('selected_width', [220, 720])
def test_solver_dock_resizes_through_analysis(app, game, monkeypatch, selected_width):
    window = game.window
    window.solver_overlay.setChecked(True)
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
    narrow = dashboard.properties.width()
    resize_dock(app, window, window.inspection_dock, 650)
    assert dashboard.properties.width() > narrow
    tree = dashboard.properties
    row = dashboard.fields['readiness']
    assert row.toolTip(1) == row.text(1) == 'Requires: a long readiness explanation ' + 'y' * 500
    assert dashboard.status.wordWrap()
    tree.header().resizeSection(1, tree.fontMetrics().horizontalAdvance(row.text(1)) + 40)
    app.processEvents()
    assert tree.horizontalScrollBar().maximum() > 0
    tree.horizontalScrollBar().setValue(tree.horizontalScrollBar().maximum())
    assert tree.visualRect(tree.indexFromItem(row, 1)).right() <= tree.viewport().rect().right()
    assert scroll.horizontalScrollBar().maximum() == 0
    resize_dock(app, window, window.inspection_dock, 220)
    for index in range(window.inspection_tabs.count()):
        window.inspection_tabs.setCurrentIndex(index)
        resize_dock(app, window, window.inspection_dock, 220)
        resize_dock(app, window, window.inspection_dock, 650)
        resize_dock(app, window, window.inspection_dock, 220)
    resize_dock(app, window, window.explorer_dock, 650)
    resize_dock(app, window, window.explorer_dock, 220)


def test_contextual_inspector_tabs_keep_dock_resizable(app, window):
    initialized(window)
    window.show()
    tabs = window.inspector_pages
    assert tabs.usesScrollButtons()
    for index in range(tabs.count()):
        if tabs.isTabVisible(index):
            tabs.setCurrentIndex(index)
            resize_dock(app, window, window.inspection_dock, 220)
            resize_dock(app, window, window.inspection_dock, 650)


@pytest.mark.parametrize('width', [220, 650])
@pytest.mark.parametrize('available', [True, False])
def test_solver_summary_rows_have_visible_text_geometry(app, game, width, available):
    window = game.window
    window.show()
    window.inspection_tabs.setCurrentWidget(window.solver_panel)
    app.processEvents()
    if not available:
        window.solver_controller.settings_changed()
    resize_dock(app, window, window.inspection_dock, width)
    dashboard = window.solver_dashboard
    scroll = window.solver_panel
    tree = dashboard.properties
    scroll.ensureWidgetVisible(tree)
    for key, row in dashboard.fields.items():
        tree.scrollToItem(row)
        assert tree.visualItemRect(row).intersects(tree.viewport().rect()), key
        for column in (0, 1):
            assert row.text(column) and row.toolTip(column)
            if column == 1 and key in ('total', 'counter', 'flags'):
                assert row.text(column) == 'Unavailable'
            else:
                assert row.toolTip(column) == row.text(column)
        tree.horizontalScrollBar().setValue(tree.horizontalScrollBar().maximum())
        assert tree.visualRect(tree.indexFromItem(row, 1)).intersects(tree.viewport().rect())
    assert bool(dashboard.fields['counts'].text(1) != '—') == available
    assert scroll.horizontalScrollBar().maximum() == 0
