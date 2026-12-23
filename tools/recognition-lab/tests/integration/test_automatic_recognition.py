import numpy as np
import pytest
from PIL import Image

from recognition_lab.app import main_window as ui
from recognition_lab.capture.frame import Frame
from recognition_lab.execution import Lifecycle
from recognition_lab.recognition.results import CompleteRecognition
from tests.integration.test_capture_continuation import initialized, window
from tests.support.cells import board, grids_result, recognition
from tests.support.operations import deliver


@pytest.fixture
def requests(window, monkeypatch):
    window.preferences_controller.values['auto_run_recognition'] = True
    pending = []
    monkeypatch.setattr(ui.QTimer, 'singleShot', lambda delay, fn: pending.append(fn) if delay == 0 else fn())
    return pending


@pytest.mark.parametrize('source', ['open', 'folder', 'screen', 'region'])
@pytest.mark.parametrize('enabled', [True, False])
def test_acquisition(app, window, requests, tmp_path, monkeypatch, source, enabled):
    window.preferences_controller.values['auto_run_recognition'] = enabled
    pixels = np.full((20, 32, 3), 42, dtype=np.uint8)
    path = tmp_path / 'board.png'
    Image.fromarray(pixels).save(path)
    if source == 'folder':
        window.folder_files = [path]
        window.folder_selected(0)
    elif source == 'open':
        monkeypatch.setattr(ui.QFileDialog, 'getOpenFileName', lambda *args: (str(path), ''))
        window.open_image()
    else:
        monkeypatch.setattr(ui, 'select_region', lambda *args: (0, 0, 32, 20))
        monkeypatch.setattr(ui, 'capture_frame', lambda *args: Frame(pixels, None, 'capture'))
        window.capture(source == 'region')

    frame = window.session.frame
    assert np.array_equal(frame.image, pixels)
    assert not window.capture_in_progress
    recorder = window.history_recorder
    context = recorder.current_context
    assert context.source_type == {'open': 'image file', 'folder': 'image file',
                                   'screen': 'screen capture', 'region': 'region capture'}[source]
    assert len(requests) == int(enabled)
    store = recorder.repository.store
    acquisitions = store.children(context.id)
    acquisition, = acquisitions
    assert acquisition.name == {
        'screen': 'Capture Screen', 'region': 'Capture Region',
        'open': 'Open Image', 'folder': 'Open Image',
    }[source]
    assert acquisition.status == Lifecycle.COMPLETED
    panel = window.performance_panel
    root, = panel._roots
    trace, = panel._traces
    assert (root.execution_id, root.label) == (acquisition.id, f'{acquisition.name} · {acquisition.readable_id}')
    assert window.live_performance.operation_for(frame.image).execution_id == acquisition.id
    assert [span.id for span in trace.spans] == [
        operation.occurrence.occurrence.span_id for operation in store.children(acquisition.id)]
    if not enabled:
        return

    initialized(window)
    prediction = board()
    result = grids_result(prediction)
    cell = recognition(frame.image, result, result.grids[0], prediction)
    calls = []

    def run(image, *args, **kwargs):
        calls.append(image)
        return CompleteRecognition(result, 'completed', cell_results={0: cell})

    monkeypatch.setattr(window.pipeline, 'run_all', run)
    window._schedule_acquired_recognition(frame)
    request, = requests
    request()
    deliver(app, window.operations)
    request()
    assert len(calls) == 1 and calls[0] is frame.image
    execution, = store.children(context.id)[len(acquisitions):]
    assert store.children(context.id)[:len(acquisitions)] == acquisitions
    assert execution.status == Lifecycle.COMPLETED
    assert panel._roots[0] == root and panel._traces[0] == trace
    assert panel._roots[1].label == f'Run All · {execution.readable_id}'
    assert panel._roots[1].execution_id == execution.id
    assert store.input_artifacts(execution.id) == store.initial_artifacts(context.id)[:1]
    assert window.session.result is result
    assert window.session.selection.grid() is None
    assert not window.result_tree.selectedItems()
    window.history_panel.select_record(execution.id)
    window.history_panel.return_to_live()
    assert requests == [request]


@pytest.mark.parametrize('source', ['file', 'screen'])
@pytest.mark.parametrize('stage', ['publication', 'refresh'])
def test_acquisition_diagnostics_failure_preserves_history_and_auto_run(
        app, window, requests, tmp_path, monkeypatch, source, stage):
    prediction = board()
    result = grids_result(prediction)

    def run(image, *args, **kwargs):
        cell = recognition(image, result, result.grids[0], prediction)
        return CompleteRecognition(result, 'completed', cell_results={0: cell})

    monkeypatch.setattr(window.pipeline, 'run_all', run)
    warnings = []
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args))
    recorder = window.history_recorder

    def fail(*args, **kwargs):
        assert recorder.acquisition_execution_id is not None
        raise RuntimeError(f'{stage} failed')

    with monkeypatch.context() as diagnostics:
        if stage == 'publication':
            diagnostics.setattr(window.live_performance, 'acquired', fail)
        else:
            refresh = window.refresh_performance

            def refresh_after_recording():
                if recorder.acquisition_execution_id is not None:
                    fail()
                refresh()

            diagnostics.setattr(window, 'refresh_performance', refresh_after_recording)
        if source == 'file':
            path = tmp_path / 'board.png'
            Image.new('RGB', (32, 20), 'white').save(path)
            window.load_image(path)
        else:
            diagnostics.setattr(ui, 'capture_frame', lambda *args:
                                Frame(np.full((20, 32, 3), 255, dtype=np.uint8), None, 'capture'))
            window.capture(False)

    assert not warnings and not window.capture_in_progress
    assert window.session.frame.image.min() == 255
    assert f'Acquisition performance update failed: RuntimeError: {stage} failed' in window.session_log.text()
    assert 'Acquisition recording failed' not in window.session_log.text()
    context = recorder.current_context
    store = recorder.repository.store
    acquisition, = store.children(context.id)
    assert acquisition.id == recorder.acquisition_execution_id and acquisition.status == Lifecycle.COMPLETED
    image, *_ = store.initial_artifacts(context.id)
    event, = store.events(acquisition.id)
    assert event.event_type == 'image_acquired' and event.artifact_ids == (image.id,)

    recognize, = requests
    recognize()
    deliver(app, window.operations)
    assert window.session.result is result
    assert recorder.current_context == context
    original, execution = store.children(context.id)
    assert original == acquisition and execution.status == Lifecycle.COMPLETED
    assert store.input_artifacts(execution.id) == (image,)


@pytest.mark.parametrize('blocked', ['no_model', 'busy', 'failed_file', 'failed_capture'])
def test_unavailable_acquisition(window, requests, tmp_path, monkeypatch, blocked):
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: None)
    path = tmp_path / 'board.png'
    original = window.session.frame
    if blocked != 'failed_file':
        Image.new('RGB', (32, 20)).save(path)
    if blocked == 'no_model':
        window.pipeline.yolo = None
    elif blocked == 'busy':
        window.operations.worker = object()
    try:
        if blocked == 'failed_capture':
            def fail(*args):
                raise ValueError('capture failed')
            monkeypatch.setattr(ui, 'capture_frame', fail)
            window.capture(False)
        else:
            window.load_image(path)
    finally:
        window.operations.worker = None
    assert (window.session.frame is original) == blocked.startswith('failed')
    if blocked.startswith('failed'):
        assert window.performance_panel._roots == ()
    window.pipeline.yolo = object()
    window.update_action_states()
    assert not requests


@pytest.mark.parametrize('interruption', ['replacement', 'operation', 'shutdown', 'capture', 'disabled', 'no_model', 'busy', 'context_invalidated', 'context_replaced'])
def test_stale_request(window, requests, tmp_path, monkeypatch, interruption):
    path = tmp_path / 'board.png'
    Image.new('RGB', (32, 20)).save(path)
    window.load_image(path)
    request, = requests
    frame = window.session.frame
    recorder = window.history_recorder
    context = recorder.current_context
    if interruption == 'replacement':
        window.load_image(path)
    elif interruption == 'operation':
        window.operations.current_job += 1
    elif interruption == 'shutdown':
        window._closing = True
    elif interruption == 'capture':
        window.capture_in_progress = True
    elif interruption == 'disabled':
        window.preferences_controller.values['auto_run_recognition'] = False
    elif interruption == 'no_model':
        window.pipeline.yolo = None
        window.update_action_states()
        assert not window.actions['all'].isEnabled()
    elif interruption == 'busy':
        window.operations.worker = object()
        window.update_action_states()
    elif interruption == 'context_invalidated':
        recorder.invalidate()
    else:
        Image.new('RGB', (32, 20), 'white').save(tmp_path / 'replacement.png')
        window.load_image(tmp_path / 'replacement.png')
    calls = []
    monkeypatch.setattr(window.recognition_controller, 'run', calls.append)
    request()
    window.capture_in_progress = False
    window.operations.worker = None
    assert not calls
    if interruption not in ('replacement', 'context_replaced'):
        assert window.session.frame is frame
    if interruption == 'replacement':
        assert window.session.frame is not frame
    if interruption == 'context_replaced':
        assert window.history_recorder.current_context != context
    if interruption == 'context_invalidated':
        assert window.history_recorder.current_context is None


def test_continuation_and_visual_changes_do_not_schedule(window, requests, monkeypatch):
    initialized(window)
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: Frame(np.zeros((20, 32, 3), dtype=np.uint8), None, 'continued'))
    window.capture(False, continuation=True)
    assert window.performance_panel._roots == ()
    window.model_controls.device.setCurrentText('cpu')
    assert not requests



def test_enabling_automatic_recognition_does_not_schedule_existing_image(window, requests):
    frame = window.session.frame
    window.preferences_controller.values['auto_run_recognition'] = False
    window.preferences_controller.values['auto_run_recognition'] = True
    assert window.session.frame is frame
    assert not requests
