"""Complete-job sequencing and publication without external artifacts."""
from types import SimpleNamespace

from tests.support.recognition import recognition_controller, recognition_session

import numpy as np
import pytest

from recognition_lab.recognition.pipeline import CellGridError, Pipeline, Settings
from recognition_lab.recognition.provenance import DetectionProvenance, GeometryProvenance
from tests.support.cells import board, grids_result, publish, recognition
from recognition_lab.recognition.results import CellRecognition, CompleteRecognition, Crop, Detection, GeometryResult, RecognitionResult
from recognition_lab.app.main_window import MainWindow


def grid(index, accepted):
    return GeometryResult(index, Crop((0, 0, 10, 10), False),
                          SimpleNamespace(accepted=accepted, final_lattice=None,
                                          candidate_geometry=SimpleNamespace(x_edges=[0., 5., 10.], y_edges=[0., 5., 10.])))


def setup_pipeline(accepted, *, cell=True):
    pipeline = Pipeline()
    pipeline.yolo, pipeline.phase = object(), object()
    pipeline.yolo_id, pipeline.phase_id = 1, 2
    pipeline.cell, pipeline.cell_id = (object(), 3) if cell else (None, None)
    calls = []
    detections = [Detection('grid', .9, (0, 0, 10, 10)) for _ in accepted]
    provenance = DetectionProvenance('cpu', 'cpu', '/d', 1, 1280, .25)
    detection_result = RecognitionResult(detections, detection_provenance=provenance)
    geometry_result = RecognitionResult(detections, [grid(i, state) for i, state in enumerate(accepted)],
                                        detection_provenance=provenance,
                                        geometry_provenance=GeometryProvenance('cpu', 'cpu', '/g', 2, 0, 8))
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
    image, settings = np.zeros((20, 32, 3), dtype=np.uint8), Settings(device='cpu')
    outcome = pipeline.run_all(image, settings, pipeline.model_ids())
    assert outcome.result is result and outcome.cell_status == status
    assert [call[0] for call in calls] == ['detect', 'geometry'] + ['cells'] * (sum(accepted) if has_cell else 0)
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
    def fail(*args): raise CellGridError('cell failed')
    pipeline.recognize_cells = fail
    outcome = pipeline.run_all(object(), Settings(), pipeline.model_ids())
    assert outcome.result is result and outcome.cell is None and outcome.cell_status == 'failed'
    assert outcome.error == 'CellGridError: cell failed' and 'Traceback' in outcome.error_details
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


def publication_controller(image, pipeline):
    logs, refresh = [], []

    def derived_changed():
        refresh.append('diagnostics')
        refresh.append('redraw')

    controller = recognition_controller(
        recognition_session(image), pipeline, SimpleNamespace(current_job=1),
        log_event=lambda *args: logs.append(args), derived_changed=derived_changed)
    return controller, logs, refresh


def previous_recognition(controller):
    prediction = board()
    previous = grids_result(prediction)
    state = controller.session.selection
    state.replace(previous, fallback_to_first_grid=True)
    publish(state, recognition(controller.session.frame.image, previous, previous.grids[0], prediction))


def test_successful_run_all_clears_inspection_selection_and_retains_cell_result():
    pipeline, _, _, result = setup_pipeline([False, True])
    image = np.zeros((20, 32, 3), dtype=np.uint8); outcome = pipeline.run_all(image, Settings(), pipeline.model_ids())
    controller, _, refresh = publication_controller(image, pipeline)
    previous_recognition(controller)
    assert controller.session.selection.select_cell(0, 0)
    controller.publish_complete(outcome, image, pipeline.model_ids())
    state = controller.session.selection
    assert state.snapshot.result is result and state.selected is None and state.grid() is None
    assert state.cell_result_for(state.snapshot.geometry_id(1)) is outcome.cell
    assert 'No grid selected' in state.cell_status
    assert refresh == ['diagnostics', 'redraw']


def test_protonet_run_all_publishes_full_board():
    from cell_recognition.models.architecture import ADAPTIVE_SURFACE_PROTO_ARCHITECTURE
    from tests.integration.test_cell_pipeline import pipeline_for

    pipeline, _, _, result = setup_pipeline([True])
    proto = pipeline_for(ADAPTIVE_SURFACE_PROTO_ARCHITECTURE)
    pipeline.cell = proto.cell
    pipeline.recognize_cells = Pipeline.recognize_cells.__get__(pipeline)
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids())
    assert outcome.cell_status == 'completed' and outcome.cell.incremental_session is None
    assert result.run_performance.cell.status == 'completed'
    controller, _, _ = publication_controller(image, pipeline)
    controller.publish_complete(outcome, image, pipeline.model_ids())
    assert controller.session.selection.selected is None
    assert not controller.session.can_continue_frame()


def test_film_context_bypass_applies_to_run_all():
    from cell_recognition.models.architecture import ADAPTIVE_SURFACE_FILM_ARCHITECTURE
    from tests.integration.test_cell_pipeline import pipeline_for

    pipeline, _, _, _ = setup_pipeline([True])
    pipeline.cell = pipeline_for(ADAPTIVE_SURFACE_FILM_ARCHITECTURE).cell
    pipeline.film_surface_context_enabled = False
    pipeline.recognize_cells = Pipeline.recognize_cells.__get__(pipeline)
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids())
    assert outcome.cell_status == 'completed'
    assert outcome.cell.film_surface_context_enabled is False and outcome.cell.incremental_session is None
    controller, _, _ = publication_controller(image, pipeline)
    controller.publish_complete(outcome, image, pipeline.model_ids())
    assert controller.session.selection.selected is None


def test_accept_result_selects_exact_geometry_node():
    _, _, _, result = setup_pipeline([False, True])
    session = recognition_session(np.zeros((20, 32, 3), dtype=np.uint8))
    state = session.selection
    controller = recognition_controller(session, Pipeline())
    controller.accept_result(result, selected_grid=result.grids[1])
    assert state.snapshot.result is result and state.grid() is result.grids[1]
    assert state.selected.kind == 'geometry'


@pytest.mark.parametrize('status', ['failed', 'no_model', 'no_geometry'])
def test_skipped_or_failed_publication_preserves_upstream_and_clears_cells(status):
    pipeline, _, _, result = setup_pipeline([status != 'no_geometry'])
    image = np.zeros((20, 32, 3), dtype=np.uint8); controller, logs, refresh = publication_controller(image, pipeline)
    previous_recognition(controller)
    if status == 'no_model':
        pipeline.cell, pipeline.cell_id = None, None
    outcome = CompleteRecognition(result, status, 'RuntimeError: problem' if status == 'failed' else None,
                                  'traceback details' if status == 'failed' else None,
                                  cell_errors={0: ('RuntimeError: problem', 'traceback details')} if status == 'failed' else {})
    controller.publish_complete(outcome, image, pipeline.model_ids())
    assert controller.session.selection.snapshot.result is result and controller.session.selection.cell_result is None
    assert ('failed' if status == 'failed' else 'skipped') in controller.session.selection.cell_status
    assert logs[-1][0] == ('error' if status == 'failed' else 'info')
    assert refresh == ['diagnostics', 'redraw']


def test_worker_generation_guard_blocks_complete_publication(monkeypatch):
    pipeline, _, _, result = setup_pipeline([True])
    image = np.zeros((20, 32, 3), dtype=np.uint8); outcome = pipeline.run_all(image, Settings(), pipeline.model_ids())
    controller, _, _ = publication_controller(image, pipeline)
    previous = RecognitionResult(); controller.session.selection.replace(previous)
    from recognition_lab.app.operations import OperationController, Worker
    monkeypatch.setattr(Worker, 'start', lambda self: None)
    generation = 1
    controller.operations = OperationController(lambda: generation, controller.log_event)
    controller.operations.start_worker(lambda: outcome,
                                   lambda value: controller.publish_complete(value, image, pipeline.model_ids()),
                                   operation='all recognition')
    generation = 2
    controller.operations.worker.run()
    assert controller.session.selection.snapshot.result is previous and controller.session.selection.cell_result is None


def test_changed_model_or_frame_does_not_publish():
    pipeline, _, _, _ = setup_pipeline([True])
    image = np.zeros((20, 32, 3), dtype=np.uint8); ids = pipeline.model_ids()
    outcome = pipeline.run_all(image, Settings(), ids)
    controller, logs, _ = publication_controller(image, pipeline)
    previous = RecognitionResult(); controller.session.selection.replace(previous)
    pipeline.cell_id += 1
    controller.publish_complete(outcome, image, ids)
    assert controller.session.selection.snapshot.result is previous
    pipeline.cell_id -= 1
    controller.session.frame.image = controller.session.frame.image.copy()
    controller.publish_complete(outcome, image, ids)
    assert controller.session.selection.snapshot.result is previous and len(logs) == 2


def test_run_all_action_enabled_without_cell_model():
    from collections import defaultdict
    class Widget:
        def setEnabled(self, value): self.enabled = bool(value)
        def setToolTip(self, value): self.tooltip = value
    pipeline, _, _, _ = setup_pipeline([True], cell=False)
    actions = defaultdict(Widget)
    window = SimpleNamespace(operations=SimpleNamespace(active=False), capture_in_progress=False,
        session=recognition_session(np.zeros((20, 32, 3), dtype=np.uint8)),
        pipeline=pipeline, actions=actions, settings=lambda: Settings(device='cpu'),
        update_command_tips=lambda *args: None, update_model_indicator=lambda: None,
        update_settings_status=lambda *args: None, overlay=SimpleNamespace(isVisible=lambda: False),
        file_list=Widget(), zoom_out=Widget(), zoom_in=Widget(), zoom_selector=Widget(),
        active_content_selector=lambda: SimpleNamespace(currentText=lambda: 'Source image'),
        update_geometry_viewer=lambda: None, geometry_viewer_active=lambda: False,
        sampling_action=Widget(), toolbar_pixel_grid=Widget(), configuration_dialog=Widget(),
        solver_dashboard=SimpleNamespace(update_summary=lambda *args: None, auto_flag=SimpleNamespace(isChecked=lambda: True)), workspace_controller=SimpleNamespace(focus_active=False))
    window.gameplay_controller = SimpleNamespace(refresh_prerequisites=lambda: [])
    window.configuration_controller = SimpleNamespace(configured_path=lambda key: None, update_profile_actions=lambda: None)
    window.model_controls = SimpleNamespace(film_surface_context=Widget())
    from recognition_lab.models.lifecycle_controller import ModelLifecycleController
    window.lifecycle_controller = SimpleNamespace(update_action_availability=lambda idle: ModelLifecycleController.update_action_availability(SimpleNamespace(actions=actions, pipeline=pipeline, configuration_controller=window.configuration_controller), idle))
    window.recognition_controller = recognition_controller(window.session, pipeline, window.operations)
    window.solver_controller = SimpleNamespace(prerequisites=lambda: ['current cell recognition'], current_result=None, status='No analysis')
    MainWindow.update_action_states(window)
    assert actions['all'].enabled and not actions['cells'].enabled
    assert not actions['dense'].enabled


def test_run_all_uses_single_guarded_worker_and_clears_old_cells(monkeypatch):
    pipeline, calls, _, result = setup_pipeline([True], cell=False)
    image = np.zeros((20, 32, 3), dtype=np.uint8); pending, invalidated = [], []
    monkeypatch.setattr('recognition_lab.recognition.controller.device_for', lambda value: 'cpu')
    operations = SimpleNamespace(active=False, start_worker=lambda fn, done, **kwargs: pending.append((fn, done, kwargs)))
    controller = recognition_controller(recognition_session(image), pipeline, operations)
    monkeypatch.setattr(controller, 'invalidate_cells', lambda: invalidated.append(True))
    controller.publish_complete = lambda value, source, ids, numeric_id: pending.append((value, source, ids))
    controller.run('all')
    assert invalidated == [True] and len(pending) == 1
    action, complete, options = pending[0]
    assert options['operation'] == 'all recognition'
    outcome = action(); complete(outcome)
    assert outcome.result is result and outcome.cell_status == 'no_model'
    assert [call[0] for call in calls] == ['detect', 'geometry']
    assert pending[-1][1] is image and pending[-1][2] == (1, 2, None)


def test_run_all_then_standalone_keeps_both_grids_and_original_job_timing():
    pipeline, calls, _, result = setup_pipeline([True, True])
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids())
    performance = result.run_performance
    controller, _, _ = publication_controller(image, pipeline)
    previous_recognition(controller)
    controller.publish_complete(outcome, image, pipeline.model_ids())
    state = controller.session.selection
    a, b = state.snapshot.geometry_id(0), state.snapshot.geometry_id(1)
    assert state.selected is None and state.cell_results() == ((a, outcome.cell), (b, outcome.cell_results[1]))
    assert [call[0] for call in calls] == ['detect', 'geometry', 'cells', 'cells']
    controller.operations = SimpleNamespace(active=False, start_worker=lambda fn, done, **kw: done(fn()))
    state.select(b)
    controller.run_cells()
    assert state.cell_result.grid is result.grids[1] and state.cell_result_for(a) is outcome.cell
    assert [call[0] for call in calls] == ['detect', 'geometry', 'cells', 'cells', 'cells']
    assert result.run_performance is performance and performance.cell_count is None


@pytest.mark.parametrize('change', ['missing provenance', 'rejected', 'wrong grid', 'non-grid', 'unloaded'])
def test_ineligible_cell_prevents_entire_run_all_publication(change):
    from dataclasses import replace

    pipeline, _, _, result = setup_pipeline([True, True])
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids())
    controller, logs, _ = publication_controller(image, pipeline)
    previous_recognition(controller)
    state = controller.session.selection
    previous = state.snapshot
    if change == 'missing provenance':
        result.geometry_provenance = None
    elif change == 'rejected':
        result.grids[0].compact_result.accepted = False
    elif change == 'wrong grid':
        outcome = replace(outcome, cell_results={0: replace(outcome.cell, grid=result.grids[1]), 1: outcome.cell_results[1]})
    elif change == 'non-grid':
        result.detections[0].name = 'timer'
    else:
        pipeline.cell = None
    controller.publish_complete(outcome, image, pipeline.model_ids())
    assert state.snapshot is previous and 'completion ignored' in logs[-1][2]


def test_run_all_failure_on_later_grid_preserves_fallback_selection():
    pipeline, _, _, result = setup_pipeline([False, True, True])
    image = np.zeros((20, 32, 3), dtype=np.uint8)

    def failed(*args):
        raise CellGridError('target failed')

    pipeline.recognize_cells = failed
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids())
    controller, _, _ = publication_controller(image, pipeline)
    controller.publish_complete(outcome, image, pipeline.model_ids())
    state = controller.session.selection
    assert state.selected == state.snapshot.detection_id(0) and 'Grid 2' in state.cell_status
    state.select(state.snapshot.geometry_id(2))
    assert 'target failed' in state.cell_status
    state.select(state.snapshot.geometry_id(1))
    assert 'target failed' in state.cell_status


def test_multigrid_partial_failure_and_publication():
    pipeline, calls, _, result = setup_pipeline([True, False, True])
    result.grids.reverse()
    original = pipeline.recognize_cells
    def recognize(image, result, grid):
        if grid.detection_index == 2:
            raise CellGridError('bad crop')
        return original(image, result, grid)
    pipeline.recognize_cells = recognize
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids())
    assert list(outcome.cell_results) == [0]
    assert list(outcome.cell_errors) == [2]
    assert outcome.cell_status == 'failed'
    assert [(i, status) for i, status, _ in result.run_performance.cell_attempts] == [(0, 'completed'), (2, 'failed')]
    controller, _, _ = publication_controller(image, pipeline)
    controller.publish_complete(outcome, image, pipeline.model_ids())
    state = controller.session.selection
    assert state.cell_result is outcome.cell_results[0]
    assert state.cell_result.grid.detection_index == 0


def test_multigrid_fatal_error_stops_later_attempts():
    pipeline, calls, _, _ = setup_pipeline([True, True])
    def fail(*args):
        raise RuntimeError('device out of memory')
    pipeline.recognize_cells = fail
    with pytest.raises(RuntimeError, match='out of memory'):
        pipeline.run_all(object(), Settings(), pipeline.model_ids())

@pytest.mark.parametrize('failed_index', [0, 1])
def test_recoverable_failure_keeps_later_results_and_original_target(failed_index):
    pipeline, _, _, result = setup_pipeline([True, True, True])
    original = pipeline.recognize_cells
    def recognize(image, result, grid):
        if grid.detection_index == failed_index:
            raise CellGridError('invalid grid')
        return original(image, result, grid)
    pipeline.recognize_cells = recognize
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids())
    assert set(outcome.cell_results) == {0, 1, 2} - {failed_index}
    controller, _, _ = publication_controller(image, pipeline)
    controller.publish_complete(outcome, image, pipeline.model_ids())
    state = controller.session.selection
    if failed_index == 0:
        assert state.selected == state.snapshot.detection_id(0)
    else:
        assert state.selected == state.snapshot.geometry_id(0)
    assert len(state.cell_results()) == 2


def test_cancellation_between_grids_and_progress():
    from concurrent.futures import CancelledError
    pipeline, calls, _, _ = setup_pipeline([True, True, True])
    progress = []
    def check():
        if progress:
            raise CancelledError()
    with pytest.raises(CancelledError):
        pipeline.run_all(object(), Settings(), pipeline.model_ids(), progress=lambda *args: progress.append(args), check_cancel=check)
    assert [call[0] for call in calls].count('cells') == 1
    assert progress == [('cell recognition', 'Grid 1 (1/3)')]


@pytest.mark.parametrize('change', ['overlap', 'missing', 'status', 'wrong_identity'])
def test_inconsistent_multi_grid_outcome_is_rejected(change):
    from dataclasses import replace
    pipeline, _, _, _ = setup_pipeline([True, True])
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids())
    if change == 'overlap':
        outcome = replace(outcome, cell_errors={0: ('bad', 'details')})
    elif change == 'missing':
        outcome = replace(outcome, cell_results={0: outcome.cell_results[0]})
    elif change == 'status':
        outcome = replace(outcome, cell_status='failed')
    else:
        outcome = replace(outcome, cell_results={0: outcome.cell_results[1], 1: outcome.cell_results[0]})
    controller, logs, _ = publication_controller(image, pipeline)
    previous_recognition(controller)
    previous = controller.session.selection.snapshot
    controller.publish_complete(outcome, image, pipeline.model_ids())
    assert controller.session.selection.snapshot is previous
    assert 'completion ignored' in logs[-1][2]


def test_multi_grid_progress_and_performance():
    pipeline, _, _, result = setup_pipeline([True, False, True])
    progress = []
    pipeline.run_all(object(), Settings(), pipeline.model_ids(), progress=lambda *args: progress.append(args))
    assert progress == [('cell recognition', 'Grid 1 (1/2)'), ('cell recognition', 'Grid 3 (2/2)')]
    assert [a[:2] for a in result.run_performance.cell_attempts] == [(0, 'completed'), (2, 'completed')]
    assert result.run_performance.cell_count is None


def test_invalid_grid_edges_fail_independently_and_unclassified_value_error_aborts():
    pipeline, calls, _, result = setup_pipeline([True, True])
    result.grids[0].compact_result.candidate_geometry.x_edges = [0., 0., 10.]
    outcome = pipeline.run_all(object(), Settings(), pipeline.model_ids())
    assert set(outcome.cell_errors) == {0} and set(outcome.cell_results) == {1}
    assert [call[3].detection_index for call in calls if call[0] == 'cells'] == [1]
    result.grids[0].compact_result.candidate_geometry.x_edges = [0., 5., 10.]
    def fail(*args):
        raise ValueError('invalid model output')
    pipeline.recognize_cells = fail
    with pytest.raises(ValueError, match='invalid model output'):
        pipeline.run_all(object(), Settings(), pipeline.model_ids())
