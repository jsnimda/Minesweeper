import numpy as np
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image
from PySide6.QtCore import QThread

from cell_recognition.incremental import IncrementalWorkload
from cell_recognition.models.architecture import INDEPENDENT_ARCHITECTURE

from recognition_lab.app import main_window as ui
from recognition_lab.capture.frame import Frame
from tests.integration.test_cell_pipeline import pipeline_for
from tests.support.cells import board, grids_result, publish, recognition
from tests.support.operations import deliver
from tests.support.qt import hold_single_shots, wait_until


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
    value = replace(value, incremental_session=SimpleNamespace(loaded_model=window.pipeline.cell))
    publish(state, value)
    state.select_cell(1, 2)
    state.select_refresh_cell(0, 1)
    window.refresh_selection()
    return value


def test_capture_continue_preserves_selection_and_updates_from_new_frame(app, window, monkeypatch):
    first = initialized(window)
    frame = Frame(np.array(Image.new('RGB', (32, 20), 'white')), None, 'new')
    calls = []
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: frame)
    def recognize(image, result, grid, *, session, cells, batch_policy):
        calls.append((image, session, cells))
        first.board.incremental_workload = IncrementalWorkload(6, (1,), (1,))
        return replace(first, source_image=image, source_result=result, grid=grid,
                       incremental_session=session, carried_forward=False)
    monkeypatch.setattr(window.pipeline, 'recognize_cells', recognize)
    assert window.actions['capture_continue'].isEnabled()
    requested, delivered = [], []

    def schedule(delay, callback):
        requested.append(delay)

        def run():
            delivered.append(QThread.currentThread())
            callback()

        qt_single_shot(0, window, run)

    monkeypatch.setattr(ui.QTimer, 'singleShot', schedule)
    window.actions['capture_continue'].trigger()
    assert window.capture_in_progress and window.session.frame is not frame
    assert requested == [250] and not delivered
    wait_until(lambda: not window.capture_in_progress, 'Qt capture timer to deliver')
    assert requested == [250] and delivered == [app.thread()]
    state = window.session.selection
    assert window.session.frame.image is frame.image and window.canvas.source_image.convert("RGB").tobytes() == frame.image.tobytes()
    assert state.selected_cell == (1, 2) and state.refresh_cells == ((0, 1),)
    assert state.cell_result.incremental_session is first.incremental_session
    assert 'carried forward' in window.result_tree.topLevelItem(0).child(0).child(0).text(0)
    assert 'Carried forward' in window.model_controls.cell_status.text()
    assert window.actions['incremental_cells'].isEnabled()
    window.actions['incremental_cells'].trigger()
    deliver(app, window.operations)
    assert calls == [(frame.image, first.incremental_session, ((0, 1),))]
    assert 'Unrequested cell predictions carried forward' in window.model_controls.cell_status.text()


def test_capture_new_invalidates(window, monkeypatch):
    initialized(window)
    frame = Frame(np.array(Image.new('RGB', (32, 20))), None, 'new')
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: frame)
    window.actions['capture_screen'].trigger()
    assert window.session.frame.image is frame.image and window.session.result is None
    assert not window.actions['capture_continue'].isEnabled()


def test_protonet_actions_explain_incremental_unavailability(window):
    from cell_recognition.models.architecture import ADAPTIVE_SURFACE_PROTO_ARCHITECTURE

    window.pipeline.cell = pipeline_for(ADAPTIVE_SURFACE_PROTO_ARCHITECTURE).cell
    prediction = board()
    result = grids_result(prediction)
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    state.select(state.snapshot.geometry_id(0))
    publish(state, recognition(window.session.frame.image, result, result.grids[0], prediction))
    state.select_refresh_cell(0, 1)
    window.refresh_selection()
    assert window.actions['cells'].isEnabled() and window.actions['all'].isEnabled()
    for key in ('incremental_cells', 'capture_continue', 'capture_region_continue'):
        assert not window.actions[key].isEnabled()
        assert 'incremental recognition is unsupported for protonet' in window.actions[key].toolTip().lower()


def test_film_context_switch_invalidates_results_and_sessions(window):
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
    assert window.actions['capture_continue'].isEnabled()
    window.solver_controller._results[state.geometry_id()] = SimpleNamespace(request=None)
    window.model_controls.film_surface_context.setChecked(False)
    assert not window.solver_controller._results
    assert state.cell_result is None and window.session.result is result and window.session.frame.image is image
    assert not state.publish_cell_result(state.geometry_id(), original)
    local = window.pipeline.recognize_cells(image, result, result.grids[0])
    assert local.incremental_session is None and local.film_surface_context_enabled is False
    publish(state, local)
    window.refresh_selection()
    assert 'bypassed' in state.cell_status
    for key in ('incremental_cells', 'capture_continue', 'capture_region_continue'):
        assert not window.actions[key].isEnabled()
        assert 'bypass' in window.actions[key].toolTip().lower()
    window.model_controls.film_surface_context.setChecked(True)
    assert state.cell_result is None and not state.publish_cell_result(state.geometry_id(), local)
    assert not window.actions['capture_continue'].isEnabled()
    fresh = window.pipeline.recognize_cells(image, result, result.grids[0])
    assert fresh.film_surface_context_enabled and fresh.incremental_session is not None
    publish(state, fresh)
    window.refresh_selection()
    assert window.actions['capture_continue'].isEnabled()


@pytest.mark.parametrize('failure', ['missing', 'dimensions', 'capture'])
def test_failed_capture_preserves_state(window, monkeypatch, failure):
    if failure != 'missing':
        initialized(window)
    state = window.session.selection
    before = (window.session.frame, window.session.generation, state.snapshot, state.cell_result,
              state.selected_cell, state.refresh_cells, window.canvas.source_image)
    warnings = []
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args))
    def capture(*args):
        if failure == 'capture':
            raise RuntimeError('capture failed')
        return Frame(np.array(Image.new('RGB', (33, 20))), None, 'wrong size')
    monkeypatch.setattr(ui, 'capture_frame', capture)
    window.capture(False, continuation=True)
    assert warnings
    assert (window.session.frame, window.session.generation, state.snapshot, state.cell_result,
            state.selected_cell, state.refresh_cells, window.canvas.source_image) == before


def test_region_continue_uses_existing_region_capture(window, monkeypatch):
    initialized(window)
    seen = []
    monkeypatch.setattr(ui, 'select_region', lambda *args: (2, 3, 32, 20))
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: (seen.append(args) or Frame(np.array(Image.new('RGB', (32, 20))), None, 'region')))
    window.actions['capture_region_continue'].trigger()
    assert seen[0][2] == (2, 3, 32, 20)
    assert window.session.frame.diagnostics == 'region'


@pytest.mark.parametrize('change', ['generation', 'grid', 'session'])
def test_delayed_capture_rejects_obsolete_request(window, monkeypatch, change):
    first = initialized(window)
    state = window.session.selection
    if change == 'grid':
        result = grids_result(board(), board(offset=12))
        window.recognition_controller.accept_result(result)
        for index in range(2):
            value = recognition(window.session.frame.image, result, result.grids[index], board())
            publish(state, replace(value, incremental_session=SimpleNamespace(loaded_model=window.pipeline.cell)))
        state.select(state.snapshot.geometry_id(0))
    warnings, captures = [], []
    pending = hold_single_shots(monkeypatch, ui.QTimer)
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args))
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: captures.append(args))
    window.capture(False, continuation=True)
    assert window.capture_in_progress and not captures and not warnings
    (delay, callback), = pending
    assert delay == 250
    if change == 'generation':
        window.set_frame(Frame(np.array(Image.new('RGB', (32, 20))), None, 'replacement'))
    elif change == 'grid':
        state.select(state.snapshot.geometry_id(1))
    else:
        publish(state, replace(first, incremental_session=SimpleNamespace(loaded_model=window.pipeline.cell)))
    before = (window.session.frame, window.session.generation, state.snapshot, state.cell_result, state.selected)
    callback()
    assert not window.capture_in_progress and not captures
    assert warnings and 'obsolete' in warnings[0][2]
    assert (window.session.frame, window.session.generation, state.snapshot, state.cell_result, state.selected) == before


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
    window.capture(True, continuation=True)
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
    window.capture(True, continuation=True)
    assert not window.capture_in_progress
    assert window.actions['capture_screen'].isEnabled()
    assert window.actions['capture_region_continue'].isEnabled()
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
    window.capture(True, continuation=True)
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
