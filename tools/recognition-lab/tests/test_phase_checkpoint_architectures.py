"""Phase checkpoint loading and inference wiring; no external artifacts required."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from grid_geometry.models.factory import architecture_spec, create_model
from grid_geometry.models.unet import BASELINE_MODEL_ID, phase_predictions
from grid_geometry.representation import REPRESENTATION_ID
from recognition_lab.pipeline import Pipeline, Settings
from recognition_lab.provenance import stage_mismatches
from recognition_lab.results import Detection, RecognitionResult


def save_checkpoint(path, architecture, *, distance=3):
    _, params = architecture_spec(architecture)
    if architecture == 'PhaseGridUNetAxial':
        params['max_relative_distance'] = distance
    model = create_model(architecture, params)
    state = {'model_id': architecture, 'representation_id': REPRESENTATION_ID,
             'model': model.state_dict()}
    state['architecture_parameters'] = params
    state['config'] = {'architecture': architecture, 'architecture_parameters': params}
    torch.save(state, path)
    return state


@pytest.mark.parametrize('architecture', [BASELINE_MODEL_ID, 'PhaseGridUNetAxial', 'PhaseGridUNetDilated', 'PhaseGridUNetDirectional', 'PhaseGridUNetLattice'])
def test_load_and_predict_checkpoint(tmp_path, architecture):
    path = tmp_path / 'model.pt'
    state = save_checkpoint(path, architecture)
    pipeline = Pipeline(); pipeline.load_phase(path)
    assert type(pipeline.phase).__name__ == architecture
    assert pipeline.phase_path == path.resolve() and pipeline.phase_id is not None
    assert pipeline.phase_identity.architecture.endswith('.' + architecture)
    assert pipeline.phase_identity.sha256 is not None and not pipeline.phase.training
    for name, value in state['model'].items():
        assert torch.equal(pipeline.phase.state_dict()[name], value)
    if architecture == 'PhaseGridUNetAxial':
        assert pipeline.phase.context.horizontal.max_relative_distance == 3
        assert pipeline.phase.context.vertical.max_relative_distance == 3
    with torch.inference_mode():
        logits = pipeline.phase(torch.zeros(1, 3, 16, 24))
        result = phase_predictions(logits)
    assert result.shape == (1, 9, 16, 24) and torch.isfinite(result).all()
    assert (result[:, :4].abs() <= 1).all() and ((result[:, 4:] >= 0) & (result[:, 4:] <= 1)).all()


@pytest.mark.parametrize('first,second', [(BASELINE_MODEL_ID, 'PhaseGridUNetAxial'), ('PhaseGridUNetAxial', BASELINE_MODEL_ID)])
def test_switch_identity_and_failed_load_preserves_current(tmp_path, first, second):
    first_path, second_path = tmp_path / 'first.pt', tmp_path / 'second.pt'
    save_checkpoint(first_path, first); state = save_checkpoint(second_path, second)
    pipeline = Pipeline(); pipeline.load_phase(first_path)
    old_model, old_id, old_identity = pipeline.phase, pipeline.phase_id, pipeline.phase_identity
    previous = pipeline._geometry_output(RecognitionResult(), Settings(device='cpu'), 'cpu')
    pipeline.load_phase(second_path)
    assert pipeline.phase is not old_model and pipeline.phase_id != old_id
    assert pipeline.phase_identity.architecture.endswith('.' + second)
    assert pipeline.phase_path == second_path.resolve()
    assert 'loaded model identity' in stage_mismatches(Settings(device='cpu'), previous.geometry_provenance,
                                                       pipeline.phase_path, pipeline.phase_id, pipeline.phase_path)
    assert previous.geometry_provenance.checkpoint_sha256 == old_identity.sha256
    fresh = pipeline._geometry_output(RecognitionResult(), Settings(device='cpu'), 'cpu')
    assert fresh is not previous and fresh.geometry_provenance.model_id == pipeline.phase_id
    current = (pipeline.phase, pipeline.phase_id, pipeline.phase_identity, pipeline.phase_path)
    state['model_id'] = 'unknown'; torch.save(state, second_path)
    with pytest.raises(ValueError): pipeline.load_phase(second_path)
    assert (pipeline.phase, pipeline.phase_id, pipeline.phase_identity, pipeline.phase_path) == current
    pipeline.unload_phase()
    assert pipeline.phase is None and pipeline.phase_identity is None and pipeline.phase_id is None


@pytest.mark.parametrize('corruption', ['unknown', 'missing_parameters', 'conflicting_config', 'representation', 'weights'])
def test_reject_bad_checkpoint_metadata_and_weights(tmp_path, corruption):
    path = tmp_path / 'bad.pt'
    state = save_checkpoint(path, 'PhaseGridUNetAxial')
    if corruption == 'unknown': state['model_id'] = 'unknown'
    if corruption == 'missing_parameters': state.pop('architecture_parameters')
    if corruption == 'conflicting_config': state['config']['architecture'] = BASELINE_MODEL_ID
    if corruption == 'representation': state['representation_id'] = 'unknown'
    if corruption == 'weights': state['model'].pop(next(iter(state['model'])))
    torch.save(state, path)
    with pytest.raises((ValueError, RuntimeError)): Pipeline().load_phase(path)


@pytest.mark.parametrize('architecture', [BASELINE_MODEL_ID, 'PhaseGridUNetAxial', 'PhaseGridUNetDilated', 'PhaseGridUNetDirectional', 'PhaseGridUNetLattice'])
@pytest.mark.parametrize('mode', ['whole', 'tiled', 'adaptive'])
def test_loaded_models_use_shared_mode_predictor_contract(tmp_path, monkeypatch, architecture, mode):
    from grid_geometry.recognition import adaptive_recognition, decoder, global_geometry, tiles
    from grid_geometry.recognition.adaptive_recognition import AdaptiveResult
    from grid_geometry.recognition.adaptive_search import SearchResult
    from grid_geometry.recognition.decoder import DecodeResult

    path = tmp_path / 'model.pt'; save_checkpoint(path, architecture)
    pipeline = Pipeline(); pipeline.load_phase(path)
    calls = []
    def forward(tensor):
        calls.append(tensor.detach().cpu().clone())
        assert not torch.is_grad_enabled() and not pipeline.phase.training
        return torch.zeros((1, 9, *tensor.shape[-2:]), device=tensor.device)
    monkeypatch.setattr(pipeline.phase, 'forward', forward)
    decoded = DecodeResult('insufficient_evidence', (), reasons=('no hypothesis',))
    monkeypatch.setattr(decoder, 'decode_phase', lambda *a, **k: decoded)
    validation = SimpleNamespace(geometry=None, accepted=False, lattice=None, boundaries={}, measurements={},
                                 reasons=(), strategy='d7.5')
    monkeypatch.setattr(global_geometry, 'recognize_global', lambda *a, **k: validation)
    def observe(rgb, tile, overlap, predict, **kwargs):
        fields, data = predict(np.full((tile, tile, 3), (32, 128, 255), dtype=np.uint8))
        assert fields.shape == (9, tile, tile) and data.shape == (3, tile, tile)
        return [], (1, 1)
    monkeypatch.setattr(tiles, 'observe_tiles', observe)
    def adaptive(image, box, padding, predict, **kwargs):
        fields, data = predict(np.full((384, 384, 3), (32, 128, 255), dtype=np.uint8))
        assert fields.shape == (9, 384, 384) and data.shape == (3, 384, 384)
        return AdaptiveResult('search_unresolved', SearchResult((0, 0, 40, 40), (), 'trial_limit'), reasons=('trial_limit',))
    monkeypatch.setattr(adaptive_recognition, 'recognize_adaptive', adaptive)
    image = Image.new('RGB', (40, 40), (32, 128, 255))
    result = pipeline.geometry(image, RecognitionResult([Detection('grid', 1., (0, 0, 40, 40))]),
                               Settings(device='cpu', mode=mode, padding=0))
    assert len(calls) == 1 and calls[0].shape == (1, 3, 384, 384)
    assert calls[0][0, 0, 100, 100].item() == pytest.approx(32 / 255)
    assert result.geometry_provenance.model_id == pipeline.phase_id
    assert len(result.grids) == 1
