"""Complete-job sequencing and publication without external artifacts."""
from types import SimpleNamespace

import numpy as np
import pytest

from recognition_lab.recognition.pipeline import Pipeline, Settings
from recognition_lab.recognition.state import RecognitionSelection
from recognition_lab.recognition.results import CellRecognition, CompleteRecognition, Crop, Detection, GeometryResult, RecognitionResult
from recognition_lab.app.main_window import MainWindow


def grid(index, accepted):
    return GeometryResult(index, Crop((0, 0, 10, 10), False),
                          SimpleNamespace(accepted=accepted, final_lattice=None,
                                          candidate_geometry=SimpleNamespace(x_edges=[0., 10.], y_edges=[0., 10.])))


def setup_pipeline(accepted, *, cell=True):
    pipeline = Pipeline()
    pipeline.yolo, pipeline.phase = object(), object()
    pipeline.yolo_id, pipeline.phase_id = 1, 2
    pipeline.cell, pipeline.cell_id = (object(), 3) if cell else (None, None)
    calls = []
    detections = [Detection('grid', .9, (0, 0, 10, 10)) for _ in accepted]
    detection_result = RecognitionResult(detections)
    geometry_result = RecognitionResult(detections, [grid(i, state) for i, state in enumerate(accepted)])
    def detect(image, settings):
        calls.append(('detect', image, settings)); return detection_result
    def geometry(image, result, settings):
        calls.append(('geometry', image, result)); return geometry_result
    def cells(image, result, selected):
        calls.append(('cells', image, result, selected))
        board = SimpleNamespace(rows=2, columns=2, extraction_valid=np.array([[True, False], [True, True]]))
        return CellRecognition(board, image, result, selected, 3, '/cell', 'digest', 'available', 25., 'cpu')
    pipeline.detect, pipeline.geometry, pipeline.recognize_cells = detect, geometry, cells
    return pipeline, calls, detection_result, geometry_result


@pytest.mark.parametrize('accepted,has_cell,status,chosen', [
    ([True], False, 'no_model', None), ([], True, 'no_geometry', None),
    ([False], True, 'no_geometry', None), ([True], True, 'completed', 0),
    ([False, True, True], True, 'completed', 1), ([True, True], True, 'completed', 0),
])
def test_run_all_stage_order_and_grid_choice(monkeypatch, accepted, has_cell, status, chosen):
    pipeline, calls, detected, result = setup_pipeline(accepted, cell=has_cell)
    ticks = iter([10., 12.5])
    monkeypatch.setattr('recognition_lab.recognition.pipeline.perf_counter', lambda: next(ticks))
    image, settings = object(), Settings(device='cpu')
    outcome = pipeline.run_all(image, settings, pipeline.model_ids())
    assert outcome.result is result and outcome.cell_status == status
    assert [call[0] for call in calls] == ['detect', 'geometry'] + (['cells'] if chosen is not None else [])
    assert calls[1][2] is detected and result.timings['job wall ms'] == 2500.
    if chosen is not None:
        assert calls[2][1] is image and calls[2][2] is result and calls[2][3] is result.grids[chosen]
        assert outcome.cell.source_result is result and outcome.cell.grid is result.grids[chosen]
    else:
        assert outcome.cell is None


def test_detection_order_not_geometry_list_order():
    pipeline, calls, _, result = setup_pipeline([True, False, True])
    result.grids.reverse()
    outcome = pipeline.run_all(object(), Settings(), pipeline.model_ids())
    assert outcome.cell.grid.detection_index == 0 and calls[-1][0] == 'cells'


def test_cell_failure_returns_upstream_and_inclusive_timing(monkeypatch):
    pipeline, _, _, result = setup_pipeline([True])
    ticks = iter([1., 4.])
    monkeypatch.setattr('recognition_lab.recognition.pipeline.perf_counter', lambda: next(ticks))
    def fail(*args): raise RuntimeError('cell failed')
    pipeline.recognize_cells = fail
    outcome = pipeline.run_all(object(), Settings(), pipeline.model_ids())
    assert outcome.result is result and outcome.cell is None and outcome.cell_status == 'failed'
    assert outcome.error == 'RuntimeError: cell failed' and 'Traceback' in outcome.error_details
    assert result.timings['job wall ms'] == 3000.


@pytest.mark.parametrize('stage', ['detect', 'geometry'])
def test_upstream_failure_propagates(stage):
    pipeline, _, _, _ = setup_pipeline([True])
    def fail(*args): raise RuntimeError(stage + ' failed')
    setattr(pipeline, stage, fail)
    with pytest.raises(RuntimeError, match=stage + ' failed'):
        pipeline.run_all(object(), Settings(), pipeline.model_ids())


def test_model_identity_change_aborts_job():
    pipeline, _, _, _ = setup_pipeline([True])
    original = pipeline.detect
    def changed(*args):
        result = original(*args); pipeline.phase_id += 1; return result
    pipeline.detect = changed
    with pytest.raises(RuntimeError, match='models changed'):
        pipeline.run_all(object(), Settings(), (1, 2, 3))


def ui_window(image, pipeline):
    selection = RecognitionSelection()
    logs, refresh = [], []
    window = SimpleNamespace(frame=SimpleNamespace(image=image), pipeline=pipeline, recognition=selection,
                             operations=SimpleNamespace(current_job=1), log_event=lambda *args: logs.append(args),
                             show_diagnostics=lambda: refresh.append('diagnostics'), redraw=lambda: refresh.append('redraw'))
    window.selected_grid = selection.grid
    window.publish_cell_result = lambda cell: MainWindow.publish_cell_result(window, cell)
    def accept(result, selected_grid=None):
        selection.replace(result, fallback_to_first_grid=True)
        if selected_grid is not None:
            index = next(i for i, value in enumerate(result.grids) if value is selected_grid)
            selection.select(selection.snapshot.geometry_id(index))
    window.accept_result = accept
    pipeline.geometry_is_current = lambda result: True
    return window, logs, refresh


def test_publish_selected_recognized_grid_and_exact_result_identity():
    pipeline, _, _, result = setup_pipeline([False, True])
    image = object(); outcome = pipeline.run_all(image, Settings(), pipeline.model_ids())
    window, _, refresh = ui_window(image, pipeline)
    window.recognition.cell_result = SimpleNamespace(board=outcome.cell.board)
    assert window.recognition.select_cell(0, 0)
    MainWindow.publish_complete(window, outcome, image, pipeline.model_ids())
    state = window.recognition
    assert state.snapshot.result is result and state.grid() is result.grids[1]
    assert state.cell_result is outcome.cell and state.cell_result.source_result is state.snapshot.result
    assert state.cell_result.grid is state.grid() and state.selected_cell is None
    assert '3 valid, 1 invalid' in state.cell_status and 'device: cpu' in state.cell_status
    assert refresh == ['diagnostics', 'redraw']


def test_accept_result_selects_exact_geometry_node():
    _, _, _, result = setup_pipeline([False, True])
    state = RecognitionSelection()
    cache = SimpleNamespace(clear=lambda: None)
    window = SimpleNamespace(canvas=SimpleNamespace(cancel_pointer=lambda: None),
        _diagnostic_cache=cache, _support_cache=cache, _global_heat_cache=cache, _global_cell_cache=cache,
        recognition=state, rebuild_result_tree=lambda: None, show_diagnostics=lambda: None,
        redraw=lambda: None, update_empty_states=lambda: None, update_action_states=lambda: None)
    MainWindow.accept_result(window, result, selected_grid=result.grids[1])
    assert state.snapshot.result is result and state.grid() is result.grids[1]
    assert state.selected.kind == 'geometry'


@pytest.mark.parametrize('status', ['failed', 'no_model', 'no_geometry'])
def test_skipped_or_failed_publication_preserves_upstream_and_clears_cells(status):
    pipeline, _, _, result = setup_pipeline([True])
    image = object(); window, logs, refresh = ui_window(image, pipeline)
    window.recognition.cell_result = object()
    outcome = CompleteRecognition(result, None, status, 'RuntimeError: problem' if status == 'failed' else None,
                                  'traceback details' if status == 'failed' else None)
    MainWindow.publish_complete(window, outcome, image, pipeline.model_ids())
    assert window.recognition.snapshot.result is result and window.recognition.cell_result is None
    assert ('failed' if status == 'failed' else 'skipped') in window.recognition.cell_status
    assert logs[-1][0] == ('error' if status == 'failed' else 'info')
    assert refresh == ['diagnostics', 'redraw']


def test_worker_generation_guard_blocks_complete_publication(monkeypatch):
    pipeline, _, _, result = setup_pipeline([True])
    image = object(); outcome = pipeline.run_all(image, Settings(), pipeline.model_ids())
    window, _, _ = ui_window(image, pipeline)
    previous = RecognitionResult(); window.recognition.replace(previous)
    from recognition_lab.app.operations import OperationController, Worker
    monkeypatch.setattr(Worker, 'start', lambda self: None)
    window.generation = 1
    window.operations = OperationController(lambda: window.generation, window.log_event)
    window.operations.start_worker(lambda: outcome,
                                   lambda value: MainWindow.publish_complete(window, value, image, pipeline.model_ids()),
                                   operation='all recognition')
    window.generation = 2
    window.operations.worker.run()
    assert window.recognition.snapshot.result is previous and window.recognition.cell_result is None


def test_changed_model_or_frame_does_not_publish():
    pipeline, _, _, _ = setup_pipeline([True])
    image = object(); ids = pipeline.model_ids()
    outcome = pipeline.run_all(image, Settings(), ids)
    window, logs, _ = ui_window(image, pipeline)
    previous = RecognitionResult(); window.recognition.replace(previous)
    pipeline.cell_id += 1
    MainWindow.publish_complete(window, outcome, image, ids)
    assert window.recognition.snapshot.result is previous
    pipeline.cell_id -= 1
    window.frame.image = object()
    MainWindow.publish_complete(window, outcome, image, ids)
    assert window.recognition.snapshot.result is previous and len(logs) == 2


def test_run_all_action_enabled_without_cell_model():
    from collections import defaultdict
    class Widget:
        def setEnabled(self, value): self.enabled = bool(value)
    pipeline, _, _, _ = setup_pipeline([True], cell=False)
    actions = defaultdict(Widget)
    window = SimpleNamespace(operations=SimpleNamespace(active=False), capture_in_progress=False, frame=SimpleNamespace(mapping=None),
        result=None, pipeline=pipeline, actions=actions, recognition=RecognitionSelection(), settings=lambda: Settings(device='cpu'),
        cell_prerequisites=lambda: ['a loaded cell model'], update_command_tips=lambda *args: None,
        update_settings_status=lambda *args: None, overlay=SimpleNamespace(isVisible=lambda: False),
        file_list=Widget(), zoom_out=Widget(), zoom_in=Widget(), zoom_selector=Widget(),
        sampling_action=Widget(), toolbar_pixel_grid=Widget(), workspace_controller=SimpleNamespace(focus_active=False))
    window.configuration_controller = SimpleNamespace(configured_path=lambda key: None)
    from recognition_lab.models.lifecycle_controller import ModelLifecycleController
    window.lifecycle_controller = SimpleNamespace(update_action_availability=lambda idle: ModelLifecycleController.update_action_availability(SimpleNamespace(actions=actions, pipeline=pipeline, configuration_controller=window.configuration_controller), idle))
    MainWindow.update_action_states(window)
    assert actions['all'].enabled and not actions['cells'].enabled
    assert not actions['dense'].enabled


def test_run_all_uses_single_guarded_worker_and_clears_old_cells(monkeypatch):
    pipeline, calls, _, result = setup_pipeline([True], cell=False)
    image = object(); pending, invalidated = [], []
    monkeypatch.setattr('recognition_lab.app.main_window.device_for', lambda value: 'cpu')
    window = SimpleNamespace(frame=SimpleNamespace(image=image), pipeline=pipeline,
        result=None, settings=lambda: Settings(device='cpu'), invalidate_cells=lambda: invalidated.append(True),
        operations=SimpleNamespace(active=False, start_worker=lambda fn, done, **kwargs: pending.append((fn, done, kwargs))),
        publish_complete=lambda value, source, ids, numeric_id: pending.append((value, source, ids)))
    MainWindow.run(window, 'all')
    assert invalidated == [True] and len(pending) == 1
    action, complete, options = pending[0]
    assert options['operation'] == 'all recognition'
    outcome = action(); complete(outcome)
    assert outcome.result is result and outcome.cell_status == 'no_model'
    assert [call[0] for call in calls] == ['detect', 'geometry']
    assert pending[-1][1] is image and pending[-1][2] == (1, 2, None)
