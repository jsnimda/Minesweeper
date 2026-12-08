from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from recognition_lab.pipeline import Pipeline, Settings
from recognition_lab.provenance import stage_mismatches, validation_errors
from recognition_lab.recognition_state import RecognitionSelection
from recognition_lab.explorer import explorer_items
from recognition_lab.results import Detection, RecognitionResult
from recognition_lab.viewer_selection import observation_source_bounds


@pytest.mark.parametrize('strategy', ['d7.5', 'd7.6', 'boundary_aware'])
def test_adaptive_pipeline_preserves_trial_artifacts_and_input(monkeypatch, strategy):
    import torch
    from grid_geometry.recognition import adaptive_recognition
    from grid_geometry.models import unet
    from grid_geometry.recognition.observation_planning import prepare_observations, observation_from_prepared
    from grid_geometry.recognition.adaptive_search import SearchResult, SearchTrial
    from grid_geometry.recognition.adaptive_recognition import AdaptiveResult
    from grid_geometry.recognition.global_geometry import GlobalGeometry

    class FakeModel:
        def to(self, device): return self
        def eval(self): return self
        def __call__(self, tensor):
            assert tensor.shape == (1, 3, 384, 384)
            assert float(tensor[0, 0, 0, 0]) == pytest.approx(32/255)
            return torch.zeros((1, 9, 384, 384))
    monkeypatch.setattr(unet, 'phase_predictions', lambda x: x)
    seen = []
    def run(image, box, padding, predict, *, settings, global_settings, input_representation):
        seen.append((image, box, padding, settings, global_settings))
        tile = prepare_observations(image, (-10, -5, 100, 100)).tiles[0]
        fields, data = predict(np.asarray(tile.image))
        obs = observation_from_prepared(tile, fields, input_array=data, input_representation=input_representation)
        trial = SearchTrial(0, 1., tile.requested_box, True, tile, obs, 0, 0)
        sr = SearchResult(tile.requested_box, (trial,), 'trial_limit')
        return AdaptiveResult('search_unresolved', sr, reasons=('trial_limit',))
    # Use a fully white-known canvas at the top left to verify normalized pixels.
    def run_known(image, box, padding, predict, **kwargs):
        seen.append((image, box, padding, kwargs['settings'], kwargs['global_settings']))
        tile = prepare_observations(image, (0, 0, 100, 100)).tiles[0]
        fields, data = predict(np.asarray(tile.image))
        obs = observation_from_prepared(tile, fields, input_array=data, input_representation=kwargs['input_representation'])
        trial = SearchTrial(0, 1., tile.requested_box, True, tile, obs, 0, 0)
        sr = SearchResult(tile.requested_box, (trial,), 'trial_limit')
        return AdaptiveResult('search_unresolved', sr, reasons=('trial_limit',))
    monkeypatch.setattr(adaptive_recognition, 'recognize_adaptive', run_known)
    pipeline = Pipeline(); pipeline.phase = FakeModel()
    image = Image.new('RGB', (200, 200), (32, 128, 255))
    detections = [Detection('grid', .9, (1.5, 2., 90., 90.)), Detection('timer', .5, (0, 0, 3, 3)),
                  Detection('grid', .8, (4., 5., 95., 95.))]
    result = pipeline.geometry(image, RecognitionResult(detections), Settings(device='cpu', mode='adaptive', strategy=strategy))
    assert len(result.grids) == len(seen) == 2
    assert [g.detection_index for g in result.grids] == [0, 2]
    assert all(item[0].size == image.size and item[1] == detections[i].box for item, i in zip(seen, (0, 2)))
    assert all(item[4].strategy == strategy for item in seen)
    assert result.geometry_provenance.mode == 'adaptive'
    grid = result.grids[0]
    assert grid.accepted_geometry is None and not grid.phase_data['observations']
    state = RecognitionSelection(); state.replace(result)
    group = state.snapshot.roots[0].children[0].children[0]
    assert group.id.kind == 'preliminary'
    trial_node = group.children[0]
    assert state.snapshot.observation(trial_node.id).input_representation == 'RGB CHW float32 divided by 255'
    assert observation_source_bounds(grid, state.snapshot.observation(trial_node.id)) == (0., 0., 100., 100.)
    assert 'Trial 0' in explorer_items(state.snapshot)[0].children[0].children[0].children[0].label


def test_adaptive_settings_and_mismatch():
    from recognition_lab.provenance import GeometryProvenance
    settings = Settings(mode='adaptive', device='cpu')
    assert not validation_errors(settings, 'geometry')
    provenance = GeometryProvenance('cpu', 'cpu', '/tmp/model', 1, 20, 'adaptive', tile=384, overlap=96)
    changed = Settings(mode='adaptive', device='cpu', overlap=80)
    assert 'tile overlap' in stage_mismatches(changed, provenance, '/tmp/model', 1, '/tmp/model')


@pytest.mark.parametrize('accepted', [False, True])
def test_candidate_uses_shared_screenshot_coordinates(monkeypatch, accepted):
    from grid_geometry.recognition import adaptive_recognition
    from grid_geometry.recognition.adaptive_recognition import AdaptiveResult
    from grid_geometry.recognition.adaptive_search import SearchResult, SourceLattice
    from grid_geometry.recognition.global_geometry import GlobalGeometry
    from grid_geometry.recognition.observation_planning import prepare_observations
    class Model:
        def to(self, device): return self
        def eval(self): return self
    image = Image.new('RGB', (200, 200))
    plan = prepare_observations(image, (-10, 20, 110, 100), scale=.5)
    geometry = GlobalGeometry(np.array([1.25, 13.5]), np.array([22.5, 35.75]), (0, 1), (0, 1))
    global_result = SimpleNamespace(accepted=accepted, geometry=geometry, lattice=None, status='accepted' if accepted else 'rejected')
    search = SearchResult((-10, 20, 110, 100), (), 'accepted', .5, SourceLattice(0, 0, 12, 12))
    adaptive = AdaptiveResult('accepted' if accepted else 'rejected', search, .5, (-10, 20, 110, 100), (12, 12),
                              plan, (), (), 0, 0, global_result, geometry, geometry if accepted else None)
    monkeypatch.setattr(adaptive_recognition, 'recognize_adaptive', lambda *a, **k: adaptive)
    pipeline = Pipeline(); pipeline.phase = Model()
    result = pipeline.geometry(image, RecognitionResult([Detection('grid', .9, (1, 20, 100, 80))]),
                               Settings(device='cpu', mode='adaptive'))
    grid = result.grids[0]
    assert grid.phase_data['adaptive'] is adaptive
    assert grid.hypotheses[0][0] is geometry.x_edges
    assert (grid.accepted_geometry is not None) == accepted
    assert grid.heatmap_transform.scale_x == .5


def test_adaptive_errors_propagate(monkeypatch):
    from grid_geometry.recognition import adaptive_recognition
    class Model:
        def to(self, device): return self
        def eval(self): return self
    def fail(*args, **kwargs):
        raise RuntimeError('model failure')
    monkeypatch.setattr(adaptive_recognition, 'recognize_adaptive', fail)
    pipeline = Pipeline(); pipeline.phase = Model()
    with pytest.raises(RuntimeError, match='model failure'):
        pipeline.geometry(Image.new('RGB', (20, 20)), RecognitionResult([Detection('grid', 1., (0, 0, 10, 10))]),
                          Settings(device='cpu', mode='adaptive'))
