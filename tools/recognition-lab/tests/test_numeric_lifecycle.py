from conftest import lifecycle_for_test_window
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from numeric_recognition.checkpoints import label_contract, preprocessing_contract
from numeric_recognition.config import TrainingConfig
from numeric_recognition.models import NUMERIC_CTC_ARCHITECTURE, NumericCTCNet
from recognition_lab.recognition.pipeline import Pipeline
from recognition_lab.recognition.provenance import DetectionProvenance
from recognition_lab.recognition.state import RecognitionSelection
from recognition_lab.recognition.results import Detection, RecognitionResult
from recognition_lab.app.main_window import MainWindow


def checkpoint(path):
    config = TrainingConfig('/nonexistent/wsl/dataset', '/nonexistent/wsl/run', epochs=1)
    state = {'checkpoint_version': 1, 'architecture': NUMERIC_CTC_ARCHITECTURE,
             'labels': label_contract(), 'preprocessing': preprocessing_contract(),
             'config': config.to_dict(), 'kind': 'best', 'epoch': 1, 'best_epoch': 1,
             'best_metric': .5, 'selection_metric': config.selection_metric,
             'history': [{'epoch': 1, 'validation': {'sequence_accuracy': .5}}],
             'model_state': NumericCTCNet().state_dict()}
    torch.save(state, path)


def test_numeric_checkpoint_portability_and_replacement(tmp_path):
    first, second = tmp_path / 'one.pt', tmp_path / 'two.pt'
    checkpoint(first); checkpoint(second)
    pipeline = Pipeline()
    pipeline.load_numeric(first, 'cpu')
    assert pipeline.numeric_path == first.resolve()
    assert pipeline.numeric_identity.sha256 and pipeline.numeric_identity.parameters == 116125
    assert pipeline.numeric.metadata['epoch'] == 1
    old_id = pipeline.numeric_id
    pipeline.load_numeric(second, 'cpu')
    assert pipeline.numeric_id != old_id and pipeline.numeric_path == second.resolve()
    current = pipeline.numeric, pipeline.numeric_id, pipeline.numeric_identity
    second.write_bytes(b'invalid')
    with pytest.raises(Exception):
        pipeline.load_numeric(second, 'cpu')
    assert (pipeline.numeric, pipeline.numeric_id, pipeline.numeric_identity) == current
    pipeline.unload_numeric()
    assert pipeline.numeric is pipeline.numeric_path is pipeline.numeric_id is pipeline.numeric_identity is None


def make_window():
    pipeline = Pipeline()
    pipeline.yolo, pipeline.yolo_id = object(), 11
    pipeline.numeric, pipeline.numeric_id = object(), 22
    image = Image.new('RGB', (40, 20))
    provenance = DetectionProvenance('cpu', 'cpu', 'detector.pt', 11, 1280, .25)
    result = RecognitionResult([Detection('timer', .8, (0, 0, 10, 10)),
                                Detection('mine_counter', .9, (10, 0, 20, 10)),
                                Detection('grid', .7, (20, 0, 30, 10))], detection_provenance=provenance)
    selection = RecognitionSelection(); selection.replace(result)
    selection.select(selection.snapshot.detection_id(0))
    pending = []
    window = SimpleNamespace(capture_in_progress=False, frame=SimpleNamespace(image=image),
                             result=result, pipeline=pipeline, recognition=selection,
                             selected_detection=selection.detection_index, show_diagnostics=lambda: None,
                             redraw=lambda: None, log_event=lambda *args: None,
                             operations=SimpleNamespace(active=False, current_job=1,
                                 start_worker=lambda fn, done, **kw: pending.append((fn, done))))
    window.numeric_prerequisites = lambda: MainWindow.numeric_prerequisites(window)
    return window, pending


def value(window, index):
    return SimpleNamespace(source_image=window.frame.image, source_result=window.result,
                           detection_index=index, detection=window.result.detections[index],
                           model_id=window.pipeline.numeric_id,
                           inference=SimpleNamespace(text='007', original_size=(10, 10), input_size=(10, 10)),
                           crop=SimpleNamespace(box=(0, 0, 10, 10), clipped=False),
                           checkpoint_path='model.pt', checkpoint_sha256='hash', fingerprint_status='available',
                           checkpoint_epoch=1, execution_device='cpu', duration_ms=1.)


def test_prerequisites_and_multiple_results_without_geometry_or_cells():
    window, pending = make_window()
    assert not window.numeric_prerequisites()
    assert window.pipeline.phase is window.pipeline.cell is None
    MainWindow.run_numeric(window); pending.pop()[1](value(window, 0))
    window.recognition.select(window.recognition.snapshot.detection_id(1))
    MainWindow.run_numeric(window); pending.pop()[1](value(window, 1))
    assert set(window.recognition.numeric_results) == {0, 1}
    window.recognition.select(window.recognition.snapshot.detection_id(2))
    assert 'a selected numeric detection' in window.numeric_prerequisites()
    window.pipeline.yolo_id = 99
    assert 'a current detection result' in window.numeric_prerequisites()
    window.pipeline.numeric = None
    assert 'a loaded numeric model' in window.numeric_prerequisites()


@pytest.mark.parametrize('change', ['selection', 'selection_return', 'frame', 'result', 'numeric_model', 'detection_model', 'revision', 'identity'])
def test_stale_numeric_completion(change):
    window, pending = make_window()
    MainWindow.run_numeric(window)
    completion = value(window, 0)
    if change == 'selection': window.recognition.select(window.recognition.snapshot.detection_id(1))
    elif change == 'selection_return':
        window.recognition.select(window.recognition.snapshot.detection_id(1))
        window.recognition.select(window.recognition.snapshot.detection_id(0))
    elif change == 'frame': window.frame = SimpleNamespace(image=Image.new('RGB', (40, 20)))
    elif change == 'result': window.result = RecognitionResult()
    elif change == 'numeric_model': window.pipeline.numeric_id += 1
    elif change == 'detection_model': window.pipeline.yolo_id += 1
    elif change == 'revision': window.recognition.clear_numeric()
    else: completion.detection = window.result.detections[1]
    pending.pop()[1](completion)
    assert not window.recognition.numeric_results


def test_numeric_results_follow_detection_dependencies():
    window, pending = make_window()
    state, result = window.recognition, window.result
    state.numeric_results[0] = value(window, 0)
    cell = object(); state.cell_result = cell
    state.select(state.snapshot.detection_id(1))
    assert 0 in state.numeric_results
    updated = RecognitionResult(list(result.detections), detection_provenance=result.detection_provenance)
    state.replace(updated, geometry_update=True)
    assert 0 in state.numeric_results
    state.replace(RecognitionResult(list(updated.detections), detection_provenance=updated.detection_provenance))
    assert not state.numeric_results


def test_model_controls_preserve_unrelated_state_and_invalidate_numeric(tmp_path):
    path = tmp_path / 'numeric.pt'; checkpoint(path)
    window, pending = make_window()
    state = window.recognition
    cell = object(); state.cell_result = cell
    snapshot = state.snapshot
    state.numeric_results[0] = value(window, 0)
    window.model_controls = SimpleNamespace(checkpoint_field=lambda key: SimpleNamespace(text=lambda: str(path)),
                                            device=SimpleNamespace(currentText=lambda: 'cpu'))
    window.update_loaded = lambda: None
    window.invalidate_cells = lambda: pytest.fail('numeric model operation cleared cells')
    window.operations.start_with_progress = lambda fn, done, **kwargs: (fn(lambda *args: None), done(None))
    lifecycle_for_test_window(window).model_action( 'numeric', True)
    assert not state.numeric_results and state.cell_result is cell and state.snapshot is snapshot
    current = window.pipeline.numeric, window.pipeline.numeric_id
    state.numeric_results[0] = object()
    path.write_bytes(b'bad checkpoint')
    with pytest.raises(Exception):
        lifecycle_for_test_window(window).model_action( 'numeric', True)
    assert (window.pipeline.numeric, window.pipeline.numeric_id) == current
    assert 0 in state.numeric_results and state.cell_result is cell
    lifecycle_for_test_window(window).model_action( 'numeric', False)
    assert window.pipeline.numeric is None and not state.numeric_results
    assert state.cell_result is cell and state.snapshot is snapshot


def test_minimal_inspector_selection():
    window, _ = make_window()
    result = value(window, 0)
    window.recognition.numeric_results[0] = result
    sections = MainWindow.selected_inspector_sections(window)
    assert sections[-1].properties[0].value == '007'
    result.inference.text = ''
    assert MainWindow.selected_inspector_sections(window)[-1].properties[0].value == '(empty prediction)'
    window.recognition.select(window.recognition.snapshot.detection_id(1))
    assert MainWindow.selected_inspector_sections(window)[-1].properties[0].value == 'Not yet recognized'


def test_detection_model_changes_invalidate_numeric_results():
    window, _ = make_window()
    state = window.recognition
    state.numeric_results[0] = value(window, 0)
    window.invalidate_cells = lambda: None
    window.update_loaded = lambda: None
    lifecycle_for_test_window(window).model_action( 'yolo', False)
    assert not state.numeric_results
    assert state.snapshot is not None
