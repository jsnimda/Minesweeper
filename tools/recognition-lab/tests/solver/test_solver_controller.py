from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cell_recognition.labels import VISIBLE_CLASSES
from recognition_lab.app.operations import Operation
from recognition_lab.capture.frame import Frame
from recognition_lab.solver_controller import SolverController, SolverSettings
from tests.support.cells import board, cell_pipeline, grids_result, publish, recognition
from tests.support.recognition import recognition_controller, recognition_session


@pytest.fixture
def setup():
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    pipeline = cell_pipeline()
    predictions = [board(), board(offset=10)]
    for value in predictions:
        value.extraction_valid[:] = True
        value.visible_predictions[:] = VISIBLE_CLASSES.index('hidden')
        value.visible_predictions[0, 0] = VISIBLE_CLASSES.index('one')
    result = grids_result(*predictions)
    session = recognition_session(image, result)
    selection = session.selection
    pending, warnings, logs, changes = [], [], [], []
    operations = SimpleNamespace(active=False, current_job=7,
        start_worker=lambda fn, done, **kwargs: pending.append((fn, done, kwargs)))
    recognition_controller(session, pipeline, operations)
    values = [publish(selection, recognition(image, result, grid, value))
              for grid, value in zip(result.grids, predictions)]
    selection.select(selection.snapshot.geometry_id(0))
    settings = [SolverSettings(mode='deduction', node_budget=100)]
    controller = SolverController(session, operations, settings=lambda: settings[0],
                                  capture_in_progress=lambda: False,
                                  changed=lambda: changes.append(True),
                                  warn=lambda *args: warnings.append(args),
                                  log_event=lambda *args: logs.append(args))
    return SimpleNamespace(session=session, selection=selection, controller=controller,
                           settings=settings, pending=pending, values=values, pipeline=pipeline,
                           logs=logs, warnings=warnings, changes=changes, image=image, result=result)


def complete(setup):
    worker, done, options = setup.pending.pop()
    assert options['operation'] == 'solver analysis'
    value = worker()
    done(value)
    return value


def test_dispatch_execution_and_per_grid_results(setup):
    a, b = (setup.selection.snapshot.geometry_id(i) for i in range(2))
    setup.controller.run()
    assert setup.controller.current_result is None and 'Analyzing' in setup.controller.status
    setup.selection.select(b)
    value = complete(setup)
    assert setup.controller.current_result is None
    assert setup.controller.result_for(a) is value
    setup.controller.run()
    second = complete(setup)
    assert setup.controller.current_result is second
    assert setup.controller.result_for(a) is value
    assert 'safe' in setup.controller.status and 'unresolved' in setup.controller.status
    assert 'Method:' in setup.controller.status and 'ms' in setup.controller.status
    assert 'proven consistent' in setup.controller.status


def test_settings_invalidation_and_stale_completion(setup):
    setup.controller.run()
    worker, done, _ = setup.pending.pop()
    value = worker()
    setup.settings[0] = SolverSettings(mode='probability', total_mines=2, node_budget=7)
    setup.controller.settings_changed()
    done(value)
    assert setup.controller.current_result is None and 'Obsolete' in setup.logs[-1][2]
    setup.controller.run()
    result = complete(setup)
    assert result.request.settings == setup.settings[0]
    assert result.analysis.mode == 'probability'
    setup.controller.settings_changed()
    assert setup.controller.current_result is None


@pytest.mark.parametrize('change', ['frame', 'geometry', 'recognition', 'clear_restore', 'model'])
def test_stale_result_and_prior_result_are_invalidated(setup, change):
    setup.controller.run(); old = complete(setup)
    setup.controller.run(); worker, done, _ = setup.pending.pop(); value = worker()
    state = setup.selection
    identity = state.geometry_id()
    if change == 'frame':
        setup.session.replace_frame(Frame(setup.image.copy(), None, 'new'))
    elif change == 'geometry':
        state.replace(setup.result, geometry_update=True)
    elif change == 'recognition':
        publish(state, replace(setup.values[0], duration_ms=99.0))
    elif change == 'clear_restore':
        state.clear_cell_result(identity)
        publish(state, setup.values[0])
    else:
        setup.pipeline.cell_id = 500
    done(value)
    assert setup.controller.current_result is None
    assert setup.controller.result_for(identity) is None
    assert 'Obsolete' in setup.logs[-1][2]
    assert old is not value


def test_invalid_extraction_blocks_dispatch_and_unsupported_class_errors(setup):
    setup.values[0].board.extraction_valid[0, 0] = False
    setup.controller.run()
    assert not setup.pending and 'valid extraction' in setup.warnings[-1][1]
    setup.values[0].board.extraction_valid[0, 0] = True
    setup.values[0].board.visible_predictions[0, 0] = VISIBLE_CLASSES.index('mine')
    setup.controller.run()
    worker, _, _ = setup.pending.pop()
    with pytest.raises(ValueError, match='terminal-game class') as exc:
        worker()
    operation = Operation(7, 'solver analysis', True, lambda _: None)
    assert setup.controller.handle_failure(operation, str(exc.value), 'details')
    assert setup.warnings[-1][0] == 'Solver analysis failed'
    assert setup.controller.current_result is None


def test_stale_failure_is_suppressed(setup):
    setup.controller.run()
    setup.controller.settings_changed()
    operation = Operation(7, 'solver analysis', True, lambda _: None)
    assert setup.controller.handle_failure(operation, 'error', 'details')
    assert not setup.warnings and 'Obsolete' in setup.logs[-1][2]


def test_status_distinguishes_unknown_and_contradictory(setup):
    setup.settings[0] = SolverSettings(mode='deduction', total_mines=1, node_budget=100)
    setup.controller.run(); complete(setup)
    assert 'consistency unknown' in setup.controller.status
    setup.settings[0] = SolverSettings(mode='deduction', total_mines=0, node_budget=100)
    setup.controller.settings_changed()
    setup.controller.run(); complete(setup)
    assert 'contradiction proven' in setup.controller.status


def test_real_worker_emits_analysis_without_a_gui_application(setup, monkeypatch):
    from recognition_lab.app.operations import OperationController, Worker

    monkeypatch.setattr(Worker, 'start', lambda self: None)
    operations = OperationController(lambda: setup.session.generation, lambda *args: None)
    setup.controller.operations = operations
    setup.controller.run()
    assert operations.active and setup.controller.current_result is None
    operations.worker.run()
    assert setup.controller.current_result is not None
    assert setup.controller.current_result.analysis.mode == 'deduction'


def test_ui_settings_preserve_unknown_manual_and_budget():
    from recognition_lab.app.main_window import MainWindow

    control = SimpleNamespace(
        solver_mode=SimpleNamespace(currentData=lambda: 'auto'),
        solver_manual_mines=SimpleNamespace(isChecked=lambda: False),
        solver_mines=SimpleNamespace(value=lambda: 8),
        solver_budget=SimpleNamespace(value=lambda: 123),
    )
    assert MainWindow.solver_settings(control) == SolverSettings('auto', None, 123)
    control.solver_manual_mines = SimpleNamespace(isChecked=lambda: True)
    assert MainWindow.solver_settings(control) == SolverSettings('auto', 8, 123)


def test_recognition_change_invalidates_only_affected_grid(setup):
    a, b = (setup.selection.snapshot.geometry_id(i) for i in range(2))
    setup.controller.run(); first = complete(setup)
    setup.selection.select(b)
    setup.controller.run(); second = complete(setup)
    setup.selection.clear_cell_result(a)
    assert setup.controller.result_for(a) is None
    assert setup.controller.result_for(b) is second
    assert first is not second


def test_default_solver_settings():
    assert SolverSettings() == SolverSettings(mode='auto', total_mines=None, node_budget=10_000)


def test_overlay_tracks_selected_grid_and_invalidations(setup):
    from recognition_lab.viewer.solver_visualization import draw_solver_overlay

    class Canvas:
        def __init__(self): self.rects = []
        def drawRect(self, rect, paint): self.rects.append((rect.left(), rect.top(), rect.right(), rect.bottom()))

    a, b = (setup.selection.snapshot.geometry_id(i) for i in range(2))
    setup.values[0].board.visible_predictions[0, 0] = VISIBLE_CLASSES.index('revealed_empty')
    setup.controller.run()
    result = complete(setup)
    assert result.analysis.safe
    canvas = Canvas()
    draw_solver_overlay(canvas, setup.controller, True, 'Source image')
    assert canvas.rects
    setup.selection.select(b)
    canvas = Canvas()
    draw_solver_overlay(canvas, setup.controller, True, 'Source image')
    assert canvas.rects == []
    setup.selection.select(a)
    canvas = Canvas()
    draw_solver_overlay(canvas, setup.controller, True, 'Recognized board')
    assert canvas.rects
    setup.selection.clear_cell_result(a)
    canvas = Canvas()
    draw_solver_overlay(canvas, setup.controller, True, 'Recognized board')
    assert canvas.rects == []


def test_probability_overlay_tracks_settings_and_recognition_invalidation(setup):
    from recognition_lab.viewer.solver_visualization import draw_solver_overlay

    class Canvas:
        def __init__(self): self.rects = []
        def drawRect(self, rect, paint): self.rects.append(rect)

    setup.settings[0] = SolverSettings(mode='probability', node_budget=100)
    setup.controller.run(); value = complete(setup)
    assert value.analysis.method == 'local_probability'
    canvas = Canvas()
    draw_solver_overlay(canvas, setup.controller, True, 'Recognized board')
    assert canvas.rects
    setup.controller.settings_changed()
    canvas = Canvas()
    draw_solver_overlay(canvas, setup.controller, True, 'Recognized board')
    assert not canvas.rects
    setup.controller.run(); complete(setup)
    setup.selection.clear_cell_result(setup.selection.geometry_id())
    canvas = Canvas()
    draw_solver_overlay(canvas, setup.controller, True, 'Source image')
    assert not canvas.rects


def test_inspector_refresh_tracks_cells_grids_and_invalidation(setup):
    from recognition_lab.inspection.inspector_controller import InspectorController

    recorded = []
    inspector = SimpleNamespace(set_selection=lambda recognition, cell: None,
                                set_solver_details=lambda detail: recorded.append(detail))
    controller = SimpleNamespace(refresh_properties=lambda: None, session=setup.session,
                                 solver_controller=setup.controller, cell_inspector=inspector)
    state = setup.selection
    a, b = (state.snapshot.geometry_id(i) for i in range(2))
    setup.values[0].board.visible_predictions[0, 0] = VISIBLE_CLASSES.index('revealed_empty')
    state.select_cell(0, 1)
    InspectorController.refresh(controller)
    assert recorded[-1].state == 'unavailable'
    setup.controller.run(); complete(setup)
    InspectorController.refresh(controller)
    assert recorded[-1].state == 'proven safe'
    state.select_cell(0, 0)
    InspectorController.refresh(controller)
    assert recorded[-1].state == 'revealed'
    state.select(b); state.select_cell(0, 1)
    InspectorController.refresh(controller)
    assert recorded[-1].state == 'unavailable'
    state.select(a); state.select_cell(0, 1)
    InspectorController.refresh(controller)
    assert recorded[-1].state == 'proven safe'
    setup.controller.settings_changed()
    InspectorController.refresh(controller)
    assert recorded[-1].state == 'unavailable'
