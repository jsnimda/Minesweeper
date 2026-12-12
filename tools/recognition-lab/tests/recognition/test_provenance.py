import numpy as np
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from recognition_lab.recognition.pipeline import Pipeline, Settings
from recognition_lab.recognition.provenance import (DetectionProvenance, GeometryProvenance, validation_errors,
                                        stage_mismatches, stage_summary)
from recognition_lab.recognition.results import Crop, Detection, GeometryResult, RecognitionResult
from recognition_lab.recognition.state import ResultSnapshot
from recognition_lab.inspection.inspector import inspector_sections


def detection_provenance(path='/models/yolo.pt', model_id=1):
    return DetectionProvenance('auto', 'cpu', path, model_id, 1280, .25)


def geometry_provenance():
    return GeometryProvenance('auto', 'cpu', '/models/phase.pt', 2, 0, 8)


def test_provenance_is_immutable():
    for record in (detection_provenance(), geometry_provenance()):
        with pytest.raises(FrozenInstanceError):
            record.requested_device = 'cuda'


@pytest.mark.parametrize(('settings', 'stage', 'valid'), [
    (Settings(imgsz=0), 'detection', False), (Settings(confidence=float('nan')), 'detection', False),
    (Settings(device='bad'), 'geometry', False), (Settings(padding=-1), 'geometry', False),
    (Settings(batch_size=0), 'geometry', False), (Settings(batch_size=129), 'geometry', False),
    (Settings(batch_size=1), 'geometry', True), (Settings(batch_size=128), 'geometry', True),
    (Settings(batch_size=True), 'geometry', False), (Settings(batch_size=0, padding=-1), 'detection', True),
    (Settings(imgsz=0), 'geometry', True), (Settings(imgsz=0), 'all', False),
    (Settings(inference_policy='bad'), 'geometry', False), (Settings(inference_policy='bad'), 'all', False),
    (Settings(inference_policy='bad'), 'detection', True), (Settings(inference_policy='sparse_tiles'), 'geometry', True),
])
def test_stage_validation(settings, stage, valid):
    assert (not validation_errors(settings, stage)) is valid


def test_device_availability_and_mismatch_policy():
    assert validation_errors(Settings(device='cuda'), 'detection', {'cpu'})
    assert not validation_errors(Settings(device='auto'), 'detection', {'cpu'})
    det = detection_provenance()
    args = (det, det.checkpoint_path, det.model_id, det.checkpoint_path)
    assert stage_mismatches(Settings(), *args) == ()
    assert 'requested device' in stage_mismatches(Settings(device='cpu'), *args)
    assert 'loaded model identity' in stage_mismatches(Settings(), det, det.checkpoint_path, 3, det.checkpoint_path)
    assert 'editable checkpoint path' in stage_mismatches(Settings(), det, det.checkpoint_path, 1, '/other.pt')
    assert 'loaded checkpoint' in stage_mismatches(Settings(), det, None, None, det.checkpoint_path)
    assert stage_mismatches(Settings(), None, None, None, '') is None
    geo = geometry_provenance()
    sparse = Settings(inference_policy='sparse_tiles')
    assert stage_mismatches(sparse, *args) == ()
    assert stage_mismatches(sparse, geo, geo.checkpoint_path, 2, geo.checkpoint_path) == ('geometry inference method',)
    assert 'Full tiles' in stage_summary('Geometry', sparse, geo, geo.checkpoint_path, 2, geo.checkpoint_path)
    assert stage_mismatches(Settings(), geo, geo.checkpoint_path, 2, geo.checkpoint_path) == ()
    assert 'inference batch size' in stage_mismatches(Settings(batch_size=16), geo, geo.checkpoint_path, 2, geo.checkpoint_path)
    assert 'initial search padding' in stage_mismatches(Settings(padding=1), geo, geo.checkpoint_path, 2, geo.checkpoint_path)
    text = stage_summary('Detection', Settings(), det, det.checkpoint_path, 1, det.checkpoint_path)
    assert 'requested device auto; resolved device cpu' in text
    assert 'no recorded completed configuration' in stage_summary('Geometry', Settings(), None, None, None, '')


class Array:
    def __init__(self, value): self.value = np.asarray(value)
    def cpu(self): return self
    def numpy(self): return self.value


class FakeDetector:
    def predict(self, **kwargs):
        self.kwargs = kwargs
        boxes = SimpleNamespace(xyxy=Array([[1.125, 2.25, 10.5, 12.75]]), conf=Array([.9]), cls=Array([0]))
        return [SimpleNamespace(names={0: 'grid'}, boxes=boxes, speed={})]


class FakePhase:
    def to(self, device): self.device = device; return self
    def eval(self): return self


def test_pipeline_capture_and_geometry_lifecycle(monkeypatch):
    monkeypatch.setattr('recognition_lab.recognition.pipeline.device_for', lambda name: 'cpu')
    pipeline = Pipeline(); pipeline.yolo = FakeDetector(); pipeline.yolo_path = Path('/models/yolo.pt'); pipeline.yolo_id = 7
    pipeline.phase = FakePhase(); pipeline.phase_path = Path('/models/phase.pt'); pipeline.phase_id = 8
    detection = pipeline.detect(np.zeros((10, 10, 3), dtype=np.uint8), Settings())
    assert detection.detection_provenance == detection_provenance(model_id=7)
    assert detection.geometry_provenance is None and pipeline.yolo.kwargs['device'] == 'cpu'
    # A non-grid detection avoids inference while exercising the actual stage boundary.
    source = Detection('timer', .8, (1, 2, 8, 9))
    detection.detections[:] = [source]
    from PIL import Image
    image = Image.new("RGB", (20, 20))
    geometry = pipeline.geometry(image, detection, Settings())
    assert geometry.detections[0] is source
    assert geometry.detection_provenance is detection.detection_provenance
    assert geometry.geometry_provenance == replace(geometry_provenance(), model_id=8)
    again = pipeline.geometry(image, geometry, Settings(batch_size=16))
    assert again.detection_provenance is detection.detection_provenance
    assert again.geometry_provenance == replace(geometry_provenance(), model_id=8, batch_size=16)
    new_detection = pipeline.detect(np.zeros((10, 10, 3), dtype=np.uint8), Settings())
    assert new_detection.geometry_provenance is None
    assert detection.detection_provenance is geometry.detection_provenance


def test_model_reload_identity_and_paths(monkeypatch, tmp_path):
    checkpoint = tmp_path / 'model.pt'; checkpoint.touch()
    class FakeYolo:
        def __init__(self, path): self.names = dict(enumerate(['game_region', 'grid', 'mine_counter', 'reset_button', 'timer', 'game_content']))
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=FakeYolo))
    pipeline = Pipeline(); pipeline.load_yolo(checkpoint)
    first = pipeline.yolo_id
    assert pipeline.yolo_path == checkpoint.resolve()
    pipeline.load_yolo(checkpoint)
    assert pipeline.yolo_id != first
    pipeline.unload_yolo()
    assert pipeline.yolo_id is None and pipeline.yolo_path is None


def test_inspector_provenance():
    grid = GeometryResult(0, Crop((0, 0, 10, 10), False), None)
    det, geo = detection_provenance(), geometry_provenance()
    result = RecognitionResult([Detection('grid', .8, (0, 0, 10, 10))], [grid], {}, det, geo)
    snapshot = ResultSnapshot(result)
    detection_sections = inspector_sections(snapshot, snapshot.roots[0].id)
    geometry_sections = inspector_sections(snapshot, snapshot.roots[0].children[0].id)
    for sections in (detection_sections, geometry_sections):
        properties = {p.name: p.value for p in sections[-1].properties}
        assert properties['Requested device'] == 'auto' and properties['Resolved execution device'] == 'cpu'
    assert result.grids[0] is grid
    assert result.detection_provenance is det and result.geometry_provenance is geo


def test_failed_or_invalid_inference_preserves_previous_result(monkeypatch):
    monkeypatch.setattr('recognition_lab.recognition.pipeline.device_for', lambda name: 'cpu')
    class FailedDetector:
        def predict(self, **kwargs): raise RuntimeError('inference failed')
    pipeline = Pipeline(); pipeline.yolo = FailedDetector()
    original = Detection('grid', .8, (1.125, 2, 10, 12))
    previous = RecognitionResult([original], detection_provenance=detection_provenance())
    with pytest.raises(RuntimeError, match='inference failed'):
        pipeline.detect(np.zeros((10, 10, 3), dtype=np.uint8), Settings())
    with pytest.raises(ValueError, match='image size'):
        pipeline.detect(np.zeros((10, 10, 3), dtype=np.uint8), Settings(imgsz=0))
    assert previous.detections[0] is original
    assert previous.detection_provenance == detection_provenance()


def test_compact_settings_are_recorded_without_legacy_selectors():
    settings = Settings()
    assert not hasattr(settings, "mode") and not hasattr(settings, "strategy")
    recorded = geometry_provenance()
    assert "compact boundary-first" in stage_summary("Geometry", settings, recorded, recorded.checkpoint_path, 2, recorded.checkpoint_path)
    assert "inference batch size" in stage_mismatches(replace(settings, batch_size=16), recorded, recorded.checkpoint_path, 2, recorded.checkpoint_path)


def test_relative_checkpoint_comparison_uses_project_root(monkeypatch, tmp_path):
    from recognition_lab.recognition import provenance as provenance_module
    project = tmp_path / 'project'
    elsewhere = tmp_path / 'elsewhere'
    project.mkdir(); elsewhere.mkdir()
    monkeypatch.setattr(provenance_module, 'PROJECT_ROOT', project)
    monkeypatch.chdir(elsewhere)
    checkpoint = project / 'models' / 'model.pt'
    det = DetectionProvenance('auto', 'cpu', str(checkpoint), 1, 1280, .25)
    geo = GeometryProvenance('auto', 'cpu', str(checkpoint), 2, 0, 8)
    assert stage_mismatches(Settings(), det, checkpoint, 1, 'models/model.pt') == ()
    assert stage_mismatches(Settings(), geo, checkpoint, 2, 'models/model.pt') == ()
    assert 'editable checkpoint path' in stage_mismatches(Settings(), det, checkpoint, 1, 'models/other.pt')
