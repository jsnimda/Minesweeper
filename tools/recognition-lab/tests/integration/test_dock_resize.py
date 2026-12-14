from threading import Event

import pytest
from PySide6.QtCore import Qt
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
    window.show()
    window.solver_dock.raise_()
    app.processEvents()
    dock = window.solver_dock
    resize_dock(app, window, dock, selected_width)
    gate = Event()
    original = solver_module._analyze_request
    def run(request):
        assert gate.wait(5)
        return original(request)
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
    window.solver_dock.raise_()
    app.processEvents()
    dashboard = window.solver_dashboard
    dashboard.update_summary(None, None, 'A long status ' + 'x' * 500,
                             ['a long readiness explanation ' + 'y' * 500], None)
    resize_dock(app, window, window.solver_dock, 220)
    scroll = window.solver_dock.widget()
    assert scroll.horizontalScrollBar().maximum() == 0
    narrow = dashboard.fields['readiness'].width()
    resize_dock(app, window, window.solver_dock, 650)
    assert dashboard.fields['readiness'].width() > narrow
    assert dashboard.fields['readiness'].wordWrap() and dashboard.status.wordWrap()
    assert scroll.horizontalScrollBar().maximum() == 0
    resize_dock(app, window, window.solver_dock, 220)
    for dock in (window.inspector_dock, window.layers_dock, window.explorer_dock):
        dock.raise_()
        app.processEvents()
        resize_dock(app, window, dock, 220)
        resize_dock(app, window, dock, 650)
        resize_dock(app, window, dock, 220)
