import numpy as np
from types import SimpleNamespace

import pytest
from PIL import Image

from recognition_lab.recognition.pipeline import Pipeline, Settings
from recognition_lab.recognition.provenance import DetectionProvenance
from recognition_lab.recognition.results import Detection, RecognitionResult, NumericFailure
from recognition_lab.inspection.inspector_controller import selected_numeric_result
from tests.integration.test_run_all_cells import setup_pipeline, publication_controller


def configure(*, phase=True, cell=True, names=('mine_counter', 'timer', 'mine_counter')):
    pipeline, calls, _, result = setup_pipeline([True] if phase else [], cell=cell)
    if not phase:
        pipeline.phase = pipeline.phase_id = None
    pipeline.numeric, pipeline.numeric_id = object(), 4
    result.detections.extend(Detection(name, .9, (0, 0, 2, 2)) for name in names)
    provenance = DetectionProvenance('cpu', 'cpu', 'detector.pt', pipeline.yolo_id, 1280, .25)
    result.detection_provenance = provenance
    detected = RecognitionResult(result.detections, detection_provenance=provenance)
    pipeline.detect = lambda image, settings: detected
    def recognize(image, source, index):
        calls.append(('numeric', index))
        return SimpleNamespace(source_image=image, source_result=source, detection_index=index,
                               detection=source.detections[index], model_id=4,
                               inference=SimpleNamespace(text=''))
    pipeline.recognize_numeric = recognize
    return pipeline, calls


@pytest.mark.parametrize('phase,cell', [(True, True), (False, False)])
def test_all_numeric_models_and_partial_models(phase, cell):
    pipeline, calls = configure(phase=phase, cell=cell)
    outcome = pipeline.run_all(object(), Settings(), pipeline.model_ids(), 4)
    expected = [i for i, d in enumerate(outcome.result.detections) if d.name in ('mine_counter', 'timer')]
    assert list(outcome.numeric_results) == expected
    assert [call[1] for call in calls if call[0] == 'numeric'] == expected
    assert all(value.inference.text == '' for value in outcome.numeric_results.values())
    assert outcome.cell_status == ('completed' if phase and cell else 'no_model')


def test_no_numeric_model_and_no_detections():
    pipeline, calls = configure(names=())
    outcome = pipeline.run_all(object(), Settings(), pipeline.model_ids(), 4)
    assert outcome.numeric_status == 'completed' and not outcome.numeric_results
    pipeline.numeric = pipeline.numeric_id = None
    outcome = pipeline.run_all(object(), Settings(), pipeline.model_ids())
    assert outcome.numeric_status == 'no_model' and not outcome.numeric_results


def test_geometry_and_numeric_failures_are_isolated():
    pipeline, _ = configure()
    def fail_geometry(*args): raise RuntimeError('geometry failed')
    pipeline.geometry = fail_geometry
    original = pipeline.recognize_numeric
    def recognize(image, result, index):
        if index == 2: raise ValueError('invalid crop')
        return original(image, result, index)
    pipeline.recognize_numeric = recognize
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids(), 4)
    assert outcome.geometry_error == 'RuntimeError: geometry failed'
    assert outcome.cell_status == 'no_geometry'
    assert set(outcome.numeric_results) == {1, 3}
    assert outcome.numeric_errors[2][0] == 'ValueError: invalid crop'
    controller, logs, _ = publication_controller(image, pipeline)
    controller.publish_complete(outcome, image, pipeline.model_ids(), 4)
    assert isinstance(controller.session.selection.numeric_results[2], NumericFailure)
    assert controller.session.selection.numeric_results[1].inference.text == ''
    assert any('invalid crop' in entry[2] for entry in logs)


def test_numeric_model_change_rejects_completion():
    pipeline, _ = configure()
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids(), 4)
    controller, _, _ = publication_controller(image, pipeline)
    pipeline.numeric_id = 5
    controller.publish_complete(outcome, image, pipeline.model_ids(), 4)
    assert controller.session.selection.snapshot is None


@pytest.mark.parametrize('mode', ['RGB', 'RGBA', 'L'])
def test_crop_pixels_match_previous_conversion(mode, monkeypatch):
    from tests.recognition.test_numeric_pipeline import Model
    pipeline = Pipeline()
    pipeline.yolo, pipeline.yolo_id = object(), 1
    pipeline.numeric = SimpleNamespace(model=Model(), metadata={})
    pipeline.numeric_id, pipeline.numeric_path = 2, 'checkpoint.pt'
    pipeline.numeric_identity = SimpleNamespace(sha256='hash', fingerprint_status='available')
    image = Image.new(mode, (8, 8))
    for y in range(8):
        for x in range(8):
            image.putpixel((x, y), (x * 20, y * 20, 50, 100) if mode == 'RGBA' else (x * 20, y * 20, 50) if mode == 'RGB' else x * 20 + y)
    result = RecognitionResult([Detection('timer', .9, (-.2, 1.1, 4.1, 9))], detection_provenance=SimpleNamespace(model_id=1))
    value = pipeline.recognize_numeric(image, result, 0)
    assert value.crop.box == (0, 1, 5, 8) and value.crop.clipped
    assert value.crop_image.size == (5, 7)
    assert value.crop_image.tobytes() == image.convert('RGB').crop(value.crop.box).tobytes()


def test_selection_changes_do_not_redirect_results():
    pipeline, _ = configure(phase=False, cell=False)
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids(), 4)
    controller, _, _ = publication_controller(image, pipeline)
    controller.session.selection.replace(RecognitionResult([Detection('timer', 1, (0, 0, 1, 1))]))
    controller.session.selection.select(controller.session.selection.snapshot.detection_id(0))
    controller.publish_complete(outcome, image, pipeline.model_ids(), 4)
    for index, value in outcome.numeric_results.items():
        controller.session.selection.select(controller.session.selection.snapshot.detection_id(index))
        assert selected_numeric_result(controller.session, controller.pipeline) is value
    assert controller.session.selection.numeric_status == 'completed'
