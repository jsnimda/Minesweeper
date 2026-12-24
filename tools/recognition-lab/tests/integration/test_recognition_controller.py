import numpy as np
from types import SimpleNamespace

import pytest
from PIL import Image
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication

from tests.support.recognition import recognition_controller, recognition_session
from recognition_lab.app.main_window import MainWindow
from recognition_lab.capture.frame import Frame
from recognition_lab.recognition.pipeline import Pipeline, Settings
from recognition_lab.recognition.provenance import DetectionProvenance
from recognition_lab.recognition.results import Detection, RecognitionResult
from recognition_lab.recognition.session import RecognitionSession
from tests.support.operations import deliver
from tests.support.cells import board, cell_pipeline, grids_result, publish, recognition


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def test_prerequisite_order_and_direct_request_guards():
    session = RecognitionSession()
    pipeline = Pipeline()
    warnings = []
    pending = []
    operations = SimpleNamespace(active=False, start_worker=lambda *args, **kw: pending.append(kw))
    settings = Settings(device='cpu', padding=-1)
    controller = recognition_controller(session, pipeline, operations,
                                        settings=lambda: settings, capture_in_progress=lambda: True,
                                        warn=lambda *args: warnings.append(args))
    missing = controller.action_prerequisites(settings, idle=False)
    assert missing['all'] == missing['yolo'] == ['an image', 'the current operation to finish', 'the YOLO model']
    assert missing['geometry'] == ['an image', 'the current operation to finish', 'detected grids',
                                   'the PhaseGridUNet model', 'Initial search padding must be an integer from 0 to 2000 pixels']
    controller.run('all')
    session.replace_frame(Frame(np.array(Image.new('RGB', (10, 10))), None, 'test'))
    controller.run('geometry')
    pipeline.phase = object()
    controller.run('all')
    controller.run_cells()
    controller.request_dense_preview()
    controller.run_numeric()
    assert warnings == [('Recognition', 'Open or capture an image first'),
                        ('Recognition', 'Run detection and obtain a grid first'),
                        ('Invalid settings', missing['geometry'][-1]),
                        ('Cell recognition', 'Requires: a loaded cell model, a selected grid with geometry')]
    assert session.selection.cell_status == 'Cell recognition unavailable: a loaded cell model, a selected grid with geometry'
    controller.run('yolo')
    assert pending == [{'operation': 'yolo recognition'}]
    operations.active = True
    controller.run('yolo')
    controller.run_cells()
    assert len(pending) == 1 and len(warnings) == 4


@pytest.mark.parametrize('mode', ['yolo', 'geometry', 'all'])
def test_worker_captures_inputs_and_publishes_on_gui_thread(mode):
    app = QApplication.instance() or QApplication([])
    image = np.array(Image.new('RGB', (40, 20)))
    provenance = DetectionProvenance('cpu', 'cpu', 'yolo.pt', 1, 1280, .25)
    previous = RecognitionResult([Detection('grid', .9, (1, 2, 12, 16))],
                                 timings={'YOLO wall ms': 3, 'job wall ms': 14},
                                 detection_provenance=provenance)
    session = recognition_session(image, previous)
    pipeline = Pipeline()
    pipeline.yolo, pipeline.yolo_id = object(), 1
    original = Settings(device='cpu', confidence=.42)
    requested = original
    calls = []
    output = RecognitionResult(list(previous.detections), detection_provenance=provenance)

    def settings():
        calls.append(('settings', QThread.currentThread() == app.thread()))
        return requested

    def detect(source, options):
        calls.append(('detect', QThread.currentThread() == app.thread(), source, options))
        return output

    def geometry(source, detected, options):
        calls.append(('geometry', QThread.currentThread() == app.thread(), source, options, detected))
        return output

    pipeline.detect = detect
    pipeline.geometry = geometry
    if mode == 'geometry':
        pipeline.phase, pipeline.phase_id = object(), 2
    controller = recognition_controller(session, pipeline, settings=settings)
    controller.operations.succeeded.connect(
        lambda op, value: calls.append(('published', QThread.currentThread() == app.thread(), session.result)))
    controller.run(mode)
    requested = Settings(device='cpu', confidence=.55)
    assert controller.operations.operation.label == f'{mode} recognition'
    if mode != 'yolo':
        assert session.result is not previous and session.result.detections[0] is previous.detections[0]
        assert session.result.detection_provenance is provenance and session.result.timings == {'YOLO wall ms': 3}
        assert session.result.grids == []
    deliver(app, controller.operations)
    assert calls[0] == ('settings', True)
    assert len(calls) == 3 and calls[-1] == ('published', True, output)
    assert calls[1][:2] == ('geometry' if mode == 'geometry' else 'detect', False)
    assert calls[1][2] is image and calls[1][3] is original
    if mode == 'geometry':
        assert calls[1][4] is previous
    assert session.result is output and output.job_scope == mode and 'job wall ms' in output.timings
    if mode == 'all':
        assert output.run_performance.model_ids == (1, None, None, None)
        assert output.run_performance.geometry.status == 'skipped (no model)'


def test_window_replaces_frame_during_recognition_and_model_work():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window.model_controls.device.setCurrentText('cpu')
        first = Frame(np.array(Image.new('RGB', (32, 24))), None, 'first')
        second = Frame(np.array(Image.new('RGB', (40, 20))), None, 'second')
        window.set_frame(first)
        window.pipeline.yolo = object()
        window.pipeline.detect = lambda *args: RecognitionResult()
        window.update_action_states()
        window.actions['yolo'].trigger()
        worker = window.operations.worker
        window.set_frame(second)
        assert window.operations.worker is worker
        deliver(app, window.operations)
        assert window.session.frame is second and window.session.result is None
        assert 'yolo recognition #1 | Obsolete completion ignored' in window.session_log.text()
        loaded = []
        window.operations.start_worker(lambda: 'model', loaded.append, False, 'phase model load')
        window.set_frame(first)
        deliver(app, window.operations)
        assert loaded == ['model'] and window.session.generation == 3
    finally:
        if window.operations.active:
            deliver(app, window.operations)
        window.close()
        app.processEvents()


@pytest.mark.parametrize('mismatch', [
    'cell image', 'cell result', 'cell grid', 'cell model',
    'numeric image', 'numeric result', 'numeric index', 'numeric key', 'numeric detection', 'numeric model',
    'detection provenance', 'geometry provenance',
])
def test_complete_rejects_mismatched_identities_before_replacement(mismatch):
    from dataclasses import replace
    from tests.integration.test_run_all_numeric import configure

    pipeline, _ = configure()
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids(), 4)
    previous = RecognitionResult()
    session = recognition_session(image, previous)
    old_snapshot = session.selection.snapshot
    events = []
    controller = recognition_controller(session, pipeline, before_replace=lambda: events.append('cancel'),
                                        snapshot_changed=lambda: events.append('changed'),
                                        log_event=lambda *args: events.append(args))
    cell = outcome.cell
    numeric = outcome.numeric_results[1]
    if mismatch == 'cell image':
        outcome = replace(outcome, cell_results={cell.grid.detection_index: replace(cell, source_image=object())})
    elif mismatch == 'cell result':
        outcome = replace(outcome, cell_results={cell.grid.detection_index: replace(cell, source_result=replace(outcome.result))})
    elif mismatch == 'cell grid':
        outcome = replace(outcome, cell_results={cell.grid.detection_index: replace(cell, grid=replace(cell.grid))})
    elif mismatch == 'cell model':
        outcome = replace(outcome, cell_results={cell.grid.detection_index: replace(cell, model_id=42)})
    elif mismatch == 'numeric image':
        outcome.numeric_results[1] = replace(numeric, source_image=object())
    elif mismatch == 'numeric result':
        outcome.numeric_results[1] = replace(numeric, source_result=replace(outcome.result))
    elif mismatch == 'numeric index':
        outcome.numeric_results[1] = replace(numeric, detection_index=2)
    elif mismatch == 'numeric key':
        outcome.numeric_results[-1] = numeric
    elif mismatch == 'numeric detection':
        outcome.numeric_results[1] = replace(numeric, detection=replace(numeric.detection))
    elif mismatch == 'numeric model':
        outcome.numeric_results[1] = replace(numeric, model_id=42)
    elif mismatch == 'detection provenance':
        outcome.result.detection_provenance = SimpleNamespace(model_id=42)
    else:
        outcome.result.geometry_provenance = SimpleNamespace(model_id=42)
    controller.publish_complete(outcome, image, pipeline.model_ids(), 4)
    assert session.selection.snapshot is old_snapshot and session.result is previous
    assert not session.selection.numeric_results and session.selection.cell_result is None
    assert len(events) == 1 and 'completion ignored' in events[0][2]
    assert events[0][0] == ('warning' if mismatch.endswith('provenance') else 'error')


def test_partial_publication_order_and_status_only_refresh():
    from tests.integration.test_run_all_numeric import configure

    pipeline, _ = configure()
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids(), 4)
    outcome.numeric_results.pop(2)
    outcome.numeric_errors[2] = ('bad crop', 'details')
    previous = RecognitionResult()
    session = recognition_session(image, previous)
    selection = session.selection
    events = []

    def record(name):
        events.append((name, session.result, set(selection.numeric_results), selection.cell_result,
                       selection.cell_status))

    controller = recognition_controller(session, pipeline, before_replace=lambda: record('cancel'),
                                        snapshot_changed=lambda: record('snapshot'),
                                        derived_changed=lambda: record('derived'),
                                        status_changed=lambda: record('status'))
    controller.publish_complete(outcome, image, pipeline.model_ids(), 4)
    assert [e[0] for e in events] == ['cancel', 'snapshot', 'derived', 'status']
    assert events[0][1] is previous and events[1][1] is outcome.result
    assert events[1][2:4] == (set(), None)
    assert events[2][2] == {1, 2, 3} and events[2][3] is outcome.cell
    assert events[3][4] == events[2][4] + ' · Run All: 1 numeric recognition failure(s)'


@pytest.mark.parametrize('key', ['phase', 'yolo', 'numeric', 'cell'])
@pytest.mark.parametrize('unload', [False, True])
def test_only_model_dependents_are_invalidated(key, unload):
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    predictions = board(), board(offset=10)
    result = grids_result(*predictions)
    session = recognition_session(image, result)
    state = session.selection
    snapshot = state.snapshot
    events = []
    controller = recognition_controller(session, cell_pipeline(), derived_changed=lambda: events.append('derived'),
                                        snapshot_changed=lambda: events.append('snapshot'))
    state.select(snapshot.geometry_id(0))
    for grid, prediction in zip(result.grids, predictions):
        publish(state, recognition(image, result, grid, prediction))
    cell, numeric, dense = state.cell_result, object(), object()
    state.numeric_results[0] = numeric
    state.dense_prediction = dense
    controller.model_changed(SimpleNamespace(key=key, changed=False))
    assert state.cell_result is cell and state.numeric_results[0] is numeric and state.dense_prediction is dense
    assert not events
    if unload:
        controller.invalidate_model_results(key)
    else:
        controller.model_changed(SimpleNamespace(key=key, changed=True))
    assert state.snapshot is snapshot and events == ['derived']
    assert state.cell_result is (cell if key == 'numeric' else None)
    assert len(state.cell_results()) == (2 if key == 'numeric' else 0)
    assert state.numeric_results.get(0) is (None if key in ('numeric', 'yolo') else numeric)
    assert state.dense_prediction is (None if key == 'phase' else dense)
    controller.models_unloaded()
    assert state.snapshot is None and state.cell_result is None and state.dense_prediction is None
    assert not state.numeric_results and events == ['derived', 'snapshot']


@pytest.mark.parametrize('obsolete', [True, False])
def test_dense_failure_is_suppressed_only_for_obsolete_observations(obsolete):
    from recognition_lab.app.operations import Operation
    from tests.inspection.test_dense_inspection import fixture

    selection, pipeline, groups, _, _ = fixture()
    warnings, logs = [], []
    operations = SimpleNamespace(active=False, start_worker=lambda *args, **kwargs: None)
    controller = recognition_controller(SimpleNamespace(selection=selection), pipeline, operations,
                                        log_event=lambda *args: logs.append(args),
                                        warn=lambda *args: warnings.append(args))
    controller.request_dense_preview()
    if obsolete:
        selection.select(groups['observations'].children[0].id)
    operation = Operation(7, 'dense prediction preview', True, lambda value: None)
    assert controller.handle_failure(operation, 'failed', 'trace')
    assert warnings == []
    assert controller.dense_preview_failed() is (not obsolete)
    assert logs == [('warning' if obsolete else 'error', 'dense prediction preview',
                     'Obsolete observation failure ignored: trace' if obsolete else 'trace', 7)]
    controller.operation_finished()
    assert controller._dense_request is None


def test_completed_log_follows_rejected_publication():
    from recognition_lab.recognition.results import CompleteRecognition

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window.set_frame(Frame(np.array(Image.new('RGB', (20, 20))), None, 'test'))
        controller = window.recognition_controller
        outcome = CompleteRecognition(RecognitionResult(), 'no_model')
        window.operations.start_worker(lambda: outcome, lambda value: controller.publish_complete(
            value, object(), window.pipeline.model_ids()), operation='all recognition')
        deliver(app, window.operations)
        assert window.session.result is None
        log = window.session_log.text()
        assert log.index('all recognition #1 | Obsolete model or frame identity') < log.index('all recognition #1 | Completed')
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize('change', ['none', 'away_back', 'frame'])
def test_numeric_worker_failure_delivery_and_cleanup(monkeypatch, change):
    from PySide6.QtWidgets import QMessageBox
    from recognition_lab.recognition.results import NumericFailure
    from tests.support.numeric import make_window

    app = QApplication.instance() or QApplication([])
    fixture, _ = make_window()
    window = MainWindow()
    calls = []

    def fail(*args):
        calls.append(('worker', QThread.currentThread() == app.thread()))
        raise ValueError('fixture failure')

    def warning(parent, title, message):
        calls.append((title, message, QThread.currentThread() == app.thread(), parent.operations.active))

    monkeypatch.setattr(QMessageBox, 'warning', warning)
    try:
        window.set_frame(fixture.session.frame)
        window.pipeline.yolo, window.pipeline.yolo_id = object(), 11
        window.pipeline.numeric, window.pipeline.numeric_id = object(), 22
        window.pipeline.recognize_numeric = fail
        window.recognition_controller.accept_result(fixture.session.result)
        tree = window.result_tree
        tree.setCurrentItem(tree.topLevelItem(1).child(1))
        window.actions['numeric'].trigger()
        assert window.operations.active
        if change == 'away_back':
            tree.setCurrentItem(tree.topLevelItem(1).child(0))
            tree.setCurrentItem(tree.topLevelItem(1).child(1))
        elif change == 'frame':
            window.set_frame(fixture.session.frame)
        deliver(app, window.operations)
        assert calls[0] == ('worker', False)
        assert window.recognition_controller._numeric_failure_handler is None
        predictions = window.session.selection.numeric_results
        if change == 'none':
            assert isinstance(predictions[0], NumericFailure)
            assert predictions[0].error == 'ValueError: fixture failure'
        else:
            assert not predictions
        if change == 'frame':
            assert len(calls) == 1 and 'Obsolete failure ignored' in window.session_log.text()
        else:
            assert calls[1:] == [('numeric recognition failed', 'ValueError: fixture failure', True, True)]
    finally:
        if window.operations.active:
            deliver(app, window.operations)
        window.close()
        app.processEvents()


def test_cell_failure_after_selection_change_preserves_new_status():
    from recognition_lab.app.operations import Operation
    from tests.integration.test_cell_pipeline import fixture

    image, result, _ = fixture()
    session = recognition_session(image, result)
    selection = session.selection
    selection.select(selection.snapshot.detection_id(0))
    pipeline = Pipeline()
    pipeline.cell, pipeline.cell_id = object(), 42
    pipeline.yolo, pipeline.yolo_id = object(), result.detection_provenance.model_id
    pipeline.phase, pipeline.phase_id = object(), result.geometry_provenance.model_id
    warnings = []
    operations = SimpleNamespace(active=False, start_worker=lambda *args, **kwargs: None)
    controller = recognition_controller(session, pipeline, operations, warn=lambda *args: warnings.append(args))
    controller.run_cells()
    assert selection.cell_status == 'Recognizing cells…'
    selection.select(None)
    operation = Operation(1, 'cell recognition', True, lambda value: None)
    assert controller.handle_failure(operation, 'failed', 'trace')
    assert warnings == [('cell recognition failed', 'failed')]
    assert selection.cell_status == 'No cell recognition result.'
    controller.operation_finished()
    assert controller._cell_request is None
    selection.select(selection.snapshot.detection_id(0))
    assert selection.cell_status == 'Cell recognition failed: failed'
