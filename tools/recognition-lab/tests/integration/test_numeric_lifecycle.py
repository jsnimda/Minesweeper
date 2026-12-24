from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from numeric_recognition.checkpoints import label_contract, preprocessing_contract
from numeric_recognition.config import TrainingConfig
from numeric_recognition.models import NUMERIC_CTC_ARCHITECTURE, NumericCTCNet
from recognition_lab.recognition.pipeline import Pipeline
from recognition_lab.recognition.provenance import GeometryProvenance
from recognition_lab.recognition.results import RecognitionResult
from recognition_lab.inspection.inspector_controller import inspection_content
from tests.support.models import lifecycle_for_test_window
from tests.support.numeric import make_window, value
from tests.support.cells import board, geometry, publish, recognition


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


def test_prerequisites_and_multiple_results_without_geometry_or_cells():
    window, pending = make_window()
    assert not window.recognition_controller.numeric_prerequisites()
    assert window.pipeline.phase is window.pipeline.cell is None
    window.recognition_controller.run_numeric(); pending.pop()[1](value(window, 0))
    window.session.selection.select(window.session.selection.snapshot.detection_id(1))
    window.recognition_controller.run_numeric(); pending.pop()[1](value(window, 1))
    assert set(window.session.selection.numeric_results) == {0, 1}
    window.session.selection.select(window.session.selection.snapshot.detection_id(2))
    assert 'a selected numeric detection' in window.recognition_controller.numeric_prerequisites()
    window.pipeline.yolo_id = 99
    assert 'a current detection result' in window.recognition_controller.numeric_prerequisites()
    window.pipeline.numeric = None
    assert 'a loaded numeric model' in window.recognition_controller.numeric_prerequisites()


@pytest.mark.parametrize('change', ['selection', 'selection_return', 'frame', 'result', 'numeric_model', 'detection_model', 'revision', 'identity'])
def test_stale_numeric_completion(change):
    window, pending = make_window()
    window.recognition_controller.run_numeric()
    completion = value(window, 0)
    if change == 'selection': window.session.selection.select(window.session.selection.snapshot.detection_id(1))
    elif change == 'selection_return':
        window.session.selection.select(window.session.selection.snapshot.detection_id(1))
        window.session.selection.select(window.session.selection.snapshot.detection_id(0))
    elif change == 'frame': window.session._frame = replace(window.session.frame, image=window.session.frame.image.copy())
    elif change == 'result': window.session.selection.replace(RecognitionResult())
    elif change == 'numeric_model': window.pipeline.numeric_id += 1
    elif change == 'detection_model': window.pipeline.yolo_id += 1
    elif change == 'revision': window.session.selection.clear_numeric()
    else: completion = replace(completion, detection=window.session.result.detections[1])
    pending.pop()[1](completion)
    assert not window.session.selection.numeric_results


def recognize_grid(window):
    pipeline = window.pipeline
    pipeline.phase, pipeline.phase_id = object(), 2
    pipeline.cell, pipeline.cell_id = object(), 3
    state, result = window.session.selection, window.session.result
    prediction = board(offset=20)
    grid = geometry(2, prediction)
    result = replace(result, grids=[grid], geometry_provenance=GeometryProvenance('cpu', 'cpu', '/g', 2, 0, 8))
    state.replace(result, geometry_update=True)
    state.select(state.snapshot.geometry_id(0))
    return publish(state, recognition(window.session.frame.image, result, grid, prediction))


def test_numeric_results_follow_detection_dependencies():
    window, pending = make_window()
    cell = recognize_grid(window)
    state, result = window.session.selection, window.session.result
    state.numeric_results[0] = value(window, 0)
    state.select(state.snapshot.detection_id(1))
    assert 0 in state.numeric_results and state.cell_result_for(state.snapshot.geometry_id(0)) is cell
    result.publish_detection(window.session.frame)
    updated = RecognitionResult().reuse_detection(result.detection_result)
    state.replace(updated, geometry_update=True)
    assert 0 in state.numeric_results and not state.cell_results()
    state.replace(RecognitionResult(list(updated.detections), detection_provenance=updated.detection_provenance))
    assert not state.numeric_results


def test_model_controls_preserve_unrelated_state_and_invalidate_numeric(tmp_path):
    path = tmp_path / 'numeric.pt'; checkpoint(path)
    window, pending = make_window()
    state = window.session.selection
    cell = recognize_grid(window)
    snapshot = state.snapshot
    state.numeric_results[0] = value(window, 0)
    window.model_controls = SimpleNamespace(checkpoint_field=lambda key: SimpleNamespace(text=lambda: str(path)),
                                            device=SimpleNamespace(currentText=lambda: 'cpu'))
    window.update_loaded = lambda: None
    window.recognition_controller.invalidate_cells = lambda: pytest.fail('numeric model operation cleared cells')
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
    window.session.selection.numeric_results[0] = result
    sections = inspection_content(window.session, window.pipeline)[0]
    assert sections[-1].properties[0].value == '007'
    result.inference.text = ''
    assert inspection_content(window.session, window.pipeline)[0][-1].properties[0].value == '(empty prediction)'
    window.session.selection.select(window.session.selection.snapshot.detection_id(1))
    assert inspection_content(window.session, window.pipeline)[0][-1].properties[0].value == 'Not yet recognized'


def test_detection_model_changes_invalidate_numeric_results():
    window, _ = make_window()
    state = window.session.selection
    state.numeric_results[0] = value(window, 0)
    window.update_loaded = lambda: None
    lifecycle_for_test_window(window).model_action( 'yolo', False)
    assert not state.numeric_results
    assert state.snapshot is not None
