import numpy as np
from types import SimpleNamespace

import pytest
from PIL import Image

from cell_recognition.models.architecture import INDEPENDENT_ARCHITECTURE

from recognition_lab.app import main_window as ui
from recognition_lab.capture.frame import Frame
from tests.integration.test_cell_pipeline import pipeline_for
from tests.support.cells import board, grids_result, publish, recognition
from tests.support.operations import deliver


qt_single_shot = ui.QTimer.singleShot


@pytest.fixture
def window(app, isolate_window_project_root, monkeypatch):
    window = ui.MainWindow()
    window.preferences_controller.values["auto_run_recognition"] = False
    window.backend.setCurrentText('Qt')
    window.hide_panel.setChecked(False)
    window.set_frame(Frame(np.array(Image.new('RGB', (32, 20))), None, 'old'))
    window.pipeline.yolo, window.pipeline.yolo_id = object(), 1
    window.pipeline.phase, window.pipeline.phase_id = object(), 2
    cell_pipeline = pipeline_for(INDEPENDENT_ARCHITECTURE)
    window.pipeline.cell, window.pipeline.cell_id = cell_pipeline.cell, cell_pipeline.cell_id
    monkeypatch.setattr(ui.QTimer, 'singleShot', lambda delay, fn: fn())
    yield window
    if window.operations.active:
        deliver(app, window.operations)
    window.close()


def initialized(window):
    prediction = board()
    result = grids_result(prediction)
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    state.select(state.snapshot.geometry_id(0))
    value = recognition(window.session.frame.image, result, result.grids[0], prediction)
    publish(state, value)
    state.select_cell(1, 2)
    window.refresh_selection()
    return value


def test_capture_new_invalidates(window, monkeypatch):
    initialized(window)
    frame = Frame(np.array(Image.new('RGB', (32, 20))), None, 'new')
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: frame)
    window.actions['capture_screen'].trigger()
    assert window.session.frame.image is frame.image and window.session.result is None


def test_film_context_switch_invalidates_results(window):
    from cell_recognition.models.architecture import ADAPTIVE_SURFACE_FILM_ARCHITECTURE

    window.pipeline.cell = pipeline_for(ADAPTIVE_SURFACE_FILM_ARCHITECTURE).cell
    prediction = board()
    result = grids_result(prediction)
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    state.select(state.snapshot.geometry_id(0))
    image = window.session.frame.image
    original = window.pipeline.recognize_cells(image, result, result.grids[0])
    publish(state, original)
    window.refresh_selection()
    assert window.model_controls.film_surface_context.isEnabled()
    window.solver_controller._results[state.geometry_id()] = SimpleNamespace(request=None)
    window.model_controls.film_surface_context.setChecked(False)
    assert not window.solver_controller._results
    assert state.cell_result is None and window.session.result is result and window.session.frame.image is image
    assert not state.publish_cell_result(state.geometry_id(), original)
    local = window.pipeline.recognize_cells(image, result, result.grids[0])
    assert local.film_surface_context_enabled is False
    publish(state, local)
    window.refresh_selection()
    assert 'bypassed' in state.cell_status
    assert 'bypass' in window.actions['cells'].toolTip().lower()
    window.model_controls.film_surface_context.setChecked(True)
    assert state.cell_result is None and not state.publish_cell_result(state.geometry_id(), local)
    fresh = window.pipeline.recognize_cells(image, result, result.grids[0])
    assert fresh.film_surface_context_enabled
    publish(state, fresh)
    window.refresh_selection()


def test_failed_capture_preserves_state(window, monkeypatch):
    initialized(window)
    state = window.session.selection
    before = (window.session.frame, window.session.generation, state.snapshot, state.cell_result,
              state.selected_cell, window.canvas.source_image)
    warnings = []
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args))
    def capture(*args):
        raise RuntimeError('capture failed')
    monkeypatch.setattr(ui, 'capture_frame', capture)
    window.capture(False)
    assert warnings
    assert (window.session.frame, window.session.generation, state.snapshot, state.cell_result,
            state.selected_cell, window.canvas.source_image) == before


def test_configuration_hidden_during_hidden_window_capture(app, window, monkeypatch):
    window.show()
    window.actions['configuration'].trigger()
    window.hide_panel.setChecked(True)
    pending, observed = [], []
    monkeypatch.setattr(ui.QTimer, 'singleShot', lambda delay, fn: pending.append(fn))
    def capture(*args):
        observed.append((window.isVisible(), window.configuration_dialog.isVisible()))
        return Frame(np.array(Image.new('RGB', (32, 20))), None, 'mock')
    monkeypatch.setattr(ui, 'capture_frame', capture)
    window.capture(False)
    try:
        assert not window.isVisible() and not window.configuration_dialog.isVisible()
        assert not window.actions['configuration'].isEnabled()
    finally:
        pending.pop()()
    assert observed == [(False, False)]
    assert window.isVisible() and window.configuration_dialog.isVisible()
    assert window.actions['configuration'].isEnabled()


def test_region_cancel_preserves_results(window, monkeypatch):
    initialized(window)
    before = (window.session.frame, window.session.generation, window.session.selection.snapshot,
              window.session.selection.cell_result)
    monkeypatch.setattr(ui, 'select_region', lambda *args: None)
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: pytest.fail('capture after cancellation'))
    window.capture(True)
    assert (window.session.frame, window.session.generation, window.session.selection.snapshot,
            window.session.selection.cell_result) == before


def test_region_capture_records_provenance_and_mapping(window, monkeypatch):
    from recognition_lab.recognition.results import DesktopMapping
    mapping = DesktopMapping(-98, 53, 32, 20, 64, 40)
    frame = Frame(np.zeros((40, 64, 3), dtype=np.uint8), mapping, 'retina')
    monitor = window.monitor.currentData()
    monkeypatch.setattr(ui, 'select_region', lambda *args: (2, 3, 32, 20))
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: frame)
    window.capture(True)
    assert window.session.frame.image is frame.image
    assert window.session.frame.capture == ui.capture_provenance('Qt', monitor, (2, 3, 32, 20), True)
    assert frame.mapping.to_desktop(64, 40) == (-66, 73)


@pytest.mark.parametrize('hide_lab', [False, True])
@pytest.mark.parametrize('outcome', ['cancel', 'failure'])
def test_selection_cleanup_restores_visibility_and_results(app, window, monkeypatch, hide_lab, outcome):
    initialized(window)
    window.show()
    window.configuration_dialog.show()
    dock = window.explorer_dock
    dock.setFloating(True)
    dock.show()
    window.overlay.show()
    window.hide_panel.setChecked(hide_lab)
    before = (window.session.frame, window.session.generation, window.session.selection.snapshot,
              window.session.selection.cell_result)
    warnings = []
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args))
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: pytest.fail('capture after selection failure'))

    def select(*args):
        assert window.capture_in_progress
        assert not window.actions['capture_screen'].isEnabled()
        assert not window.overlay.isVisible()
        assert window.isVisible() is not hide_lab
        assert window.configuration_dialog.isVisible() is not hide_lab
        assert dock.isVisible() is not hide_lab
        if outcome == 'failure':
            raise ValueError('selection failed')
        return None

    monkeypatch.setattr(ui, 'select_region', select)
    window.capture(True)
    assert not window.capture_in_progress
    assert window.actions['capture_screen'].isEnabled()
    assert window.actions['capture_region'].isEnabled()
    assert window.isVisible() and window.configuration_dialog.isVisible() and dock.isVisible()
    assert window.overlay.isVisible()
    assert bool(warnings) == (outcome == 'failure')
    assert (window.session.frame, window.session.generation, window.session.selection.snapshot,
            window.session.selection.cell_result) == before
    window.overlay.hide()


@pytest.mark.parametrize('change', ['identity', 'geometry', 'ambiguous'])
def test_region_capture_rejects_monitor_change_during_delay(window, monkeypatch, change):
    from PySide6.QtCore import QRect

    initialized(window)
    before = (window.session.frame, window.session.generation, window.session.selection.snapshot,
              window.session.selection.cell_result)
    first = SimpleNamespace(geometry=lambda: QRect(0, 0, 100, 100))
    replacement = SimpleNamespace(geometry=lambda: QRect(0, 0, 100, 100))
    current = [first]
    def screen(*args):
        if current[0] is None:
            raise ValueError('ambiguous monitor')
        return current[0]
    pending, warnings = [], []
    monkeypatch.setattr(ui, 'screen_for_monitor', screen)
    monkeypatch.setattr(ui, 'select_region', lambda *args: (2, 3, 32, 20))
    monkeypatch.setattr(ui.QTimer, 'singleShot', lambda delay, callback: pending.append(callback))
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args))
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: pytest.fail('capture after monitor change'))
    window.capture(True)
    assert window.capture_in_progress
    if change == 'identity':
        current[0] = replacement
    elif change == 'geometry':
        first.geometry = lambda: QRect(0, 0, 101, 100)
    else:
        current[0] = None
    pending.pop()()
    assert warnings and not window.capture_in_progress
    assert (window.session.frame, window.session.generation, window.session.selection.snapshot,
            window.session.selection.cell_result) == before


def test_region_selection_and_capture_keep_windows_hidden(window, monkeypatch):
    window.show()
    window.configuration_dialog.show()
    window.overlay.show()
    window.hide_panel.setChecked(True)
    pending = []
    monkeypatch.setattr(ui.QTimer, 'singleShot', lambda delay, callback: pending.append(callback))
    def select(*args):
        assert window.capture_in_progress
        assert not window.isVisible() and not window.configuration_dialog.isVisible()
        assert not window.overlay.isVisible()
        return (2, 3, 32, 20)
    def capture(*args):
        assert window.capture_in_progress
        assert not window.isVisible() and not window.configuration_dialog.isVisible()
        assert not window.overlay.isVisible()
        return Frame(np.zeros((20, 32, 3), dtype=np.uint8), None, 'new')
    monkeypatch.setattr(ui, 'select_region', select)
    monkeypatch.setattr(ui, 'capture_frame', capture)
    window.capture(True)
    assert window.capture_in_progress and not window.isVisible()
    pending.pop()()
    assert not window.capture_in_progress
    assert window.isVisible() and window.configuration_dialog.isVisible()
    assert window.session.frame.diagnostics == 'new'


@pytest.mark.parametrize('count', [0, 2])
def test_region_capture_rejects_missing_or_ambiguous_backend_monitor(window, monkeypatch, count):
    monitor = dict(left=0, top=0, width=100, height=100)
    screen = window.monitor.currentData()
    pending, warnings = [], []
    monkeypatch.setattr(window.backend, 'currentText', lambda: 'MSS')
    monkeypatch.setattr(window.monitor, 'currentData', lambda: monitor)
    monkeypatch.setattr(ui, 'screen_for_monitor', lambda *args: screen)
    monkeypatch.setattr(ui, 'select_region', lambda *args: (2, 3, 32, 20))
    monkeypatch.setattr(ui, 'monitors', lambda backend: [('monitor', dict(monitor))] * count)
    monkeypatch.setattr(ui.QTimer, 'singleShot', lambda delay, callback: pending.append(callback))
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args))
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: pytest.fail('capture with stale backend monitor'))
    before = window.session.frame
    window.capture(True)
    pending.pop()()
    assert warnings and not window.capture_in_progress and window.session.frame is before
