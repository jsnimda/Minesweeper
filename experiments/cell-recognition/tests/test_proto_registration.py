from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from cell_recognition.checkpoints import TORCH_EXTRACTOR, load_model_from_checkpoint
from cell_recognition.config import TrainingConfig, load_config
from cell_recognition.dataset.schema import label_contract
from cell_recognition.decoding import decode_visible
from cell_recognition.experiment import run_experiment
from cell_recognition.incremental import IncrementalBoardSession
from cell_recognition.inference import recognize_board
from cell_recognition.models import AdaptiveSurfaceProtoNet, DualHeadOutput, ModelSpec, create_model
from cell_recognition.models.architecture import (
    ADAPTIVE_SURFACE_PROTO_ARCHITECTURE, ADAPTIVE_SURFACE_FILM_ARCHITECTURE,
    BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE, INDEPENDENT_ARCHITECTURE,
)
from cell_recognition.training import train_epoch


ARCHITECTURES = (INDEPENDENT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE,
                 ADAPTIVE_SURFACE_FILM_ARCHITECTURE, ADAPTIVE_SURFACE_PROTO_ARCHITECTURE)


def checkpoint(config):
    spec = config.model_spec
    return {'checkpoint_version': 1, 'kind': 'best', 'run_id': 'portable', 'architecture': spec.architecture,
            'model_config': {k: v for k, v in asdict(spec).items() if k != 'architecture'},
            'model_state': create_model(spec).state_dict(), 'config': config.to_dict(), 'labels': label_contract(),
            'preprocessing': config.preprocessing, 'selection_metric': config.selection_metric,
            'extraction_implementation': TORCH_EXTRACTOR, 'epoch': 1,
            'history': [{'epoch': 1, 'validation': {}}], 'optimizer_updates': 1,
            'best_epoch': 1, 'best_metric': 1., 'dataset': {'config_sha256': 'original'}}


def test_registration_and_configuration():
    spec = ModelSpec(architecture=ADAPTIVE_SURFACE_PROTO_ARCHITECTURE)
    assert spec.is_adaptive and spec.embedding_dim == 128
    assert spec.input_height is spec.input_width is None
    assert isinstance(create_model(spec), AdaptiveSurfaceProtoNet)
    template = Path(__file__).resolve().parents[1] / 'configs' / 'adaptive_surface_proto.toml'
    config = load_config(template)
    film = load_config(template.with_name('adaptive_surface_film.toml'))
    assert config.model_spec == spec and config.extraction_options == film.extraction_options
    assert config.run_dir != film.run_dir
    for fields in ({'embedding_dim': 64}, {'input_height': 32}, {'input_channels': 1}):
        with pytest.raises(ValueError):
            ModelSpec(architecture=spec.architecture, **fields)
    with pytest.raises(ValueError):
        replace(config, extraction_method='nearest')


@pytest.mark.parametrize('architecture', ARCHITECTURES)
def test_strict_checkpoint_reconstruction_and_compatibility(tmp_path, architecture):
    config = TrainingConfig(tmp_path / 'data', tmp_path / 'run', architecture=architecture)
    state = checkpoint(config)
    path = tmp_path / 'model.pt'
    torch.save(state, path)
    loaded = load_model_from_checkpoint(path, device='cpu', expected_spec=config.model_spec)
    assert type(loaded.model) is type(create_model(config.model_spec))
    for name, tensor in loaded.model.state_dict().items():
        torch.testing.assert_close(tensor, state['model_state'][name], rtol=0, atol=0)
    if architecture == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE:
        state['model_state'].pop('encoder.block1.0.weight')
        torch.save(state, path)
        with pytest.raises(RuntimeError, match='Missing key'):
            load_model_from_checkpoint(path, device='cpu')


def test_full_board_inference_uses_final_logits_and_visible_decoder(tmp_path, monkeypatch):
    config = TrainingConfig(tmp_path / 'data', tmp_path / 'run', architecture=ADAPTIVE_SURFACE_PROTO_ARCHITECTURE)
    path = tmp_path / 'model.pt'
    torch.save(checkpoint(config), path)
    loaded = load_model_from_checkpoint(path, device='cpu')
    original = loaded.model.forward
    captured = []
    def patched(*args):
        output = original(*args)
        output = output._replace(surface_logits=output.pass1_surface_logits + torch.tensor([0., 4.]))
        captured.append(output)
        return output
    monkeypatch.setattr(loaded.model, 'forward', patched)
    image = np.full((24, 30, 3), 120, dtype=np.uint8)
    result = recognize_board(loaded, image, [0., 10., 20., 30.], [0., 12., 24.])
    output = captured[0]
    decoded = decode_visible(DualHeadOutput(output.surface_logits, output.content_logits))
    np.testing.assert_allclose(result.surface_logits, output.surface_logits.numpy().reshape(2, 3, 2))
    np.testing.assert_allclose(result.content_logits, output.content_logits.numpy().reshape(2, 3, 15))
    np.testing.assert_allclose(result.visible_probabilities, decoded.conditional_visible_probabilities.numpy().reshape(2, 3, 16))
    assert not torch.equal(output.surface_logits, output.pass1_surface_logits)
    assert result.cell_images.shape == (2, 3, 11, 11, 3)


def test_incremental_guard(tmp_path):
    config = TrainingConfig(tmp_path / 'missing', tmp_path / 'run', architecture=ADAPTIVE_SURFACE_PROTO_ARCHITECTURE)
    path = tmp_path / 'model.pt'
    torch.save(checkpoint(config), path)
    loaded = load_model_from_checkpoint(path, device='cpu')
    with pytest.raises(NotImplementedError, match='incremental'):
        IncrementalBoardSession(loaded)


@pytest.mark.parametrize('settings', [
    {'weights': {'content': -1}}, {'weights': {'relation': float('nan')}},
    {'curriculum': {'group_dropout': 1.1}}, {'curriculum': {'phase1_fraction': True}},
    {'curriculum': {'phase1_fraction': .8, 'phase2_fraction': .4}},
    {'max_pairs_per_board': -1}, {'metric_margin': float('inf')}, {'unexpected': 1},
    {'supervision_strategy': 'unknown'}, {'reference_limit': 0}, {'reference_limit': 33},
    {'reference_limit': 3}, {'consistency_weight': .5},
    {'supervision_strategy': 'direct_prototypes'},
    {'supervision_strategy': 'direct_prototypes', 'max_pairs_per_board': 0, 'weights': {'metric': .25}},
    {'supervision_strategy': 'direct_prototypes', 'max_pairs_per_board': 1, 'weights': {'metric': 0}},
    {'supervision_strategy': 'direct_prototypes', 'max_pairs_per_board': 0, 'weights': {'metric': 0}, 'consistency_weight': float('nan')},
])
def test_invalid_prototype_training_settings(tmp_path, settings):
    with pytest.raises(ValueError, match='prototype'):
        TrainingConfig(tmp_path / 'data', tmp_path / 'run', architecture=ADAPTIVE_SURFACE_PROTO_ARCHITECTURE,
                       prototype=settings)


def test_historical_proto_checkpoint_without_training_settings_loads(tmp_path):
    config = TrainingConfig(tmp_path / 'data', tmp_path / 'run', architecture=ADAPTIVE_SURFACE_PROTO_ARCHITECTURE)
    state = checkpoint(config)
    state['config'].pop('prototype')
    path = tmp_path / 'legacy.pt'
    torch.save(state, path)
    assert isinstance(load_model_from_checkpoint(path, device='cpu').model, AdaptiveSurfaceProtoNet)


def test_legacy_prototype_bias_migration_is_strict(tmp_path):
    config = TrainingConfig(tmp_path / 'data', tmp_path / 'run', architecture=ADAPTIVE_SURFACE_PROTO_ARCHITECTURE)
    state = checkpoint(config)
    path = tmp_path / 'model.pt'
    state['model_state'].pop('all_blank_bias')
    torch.save(state, path)
    loaded = load_model_from_checkpoint(path, device='cpu')
    assert loaded.model.all_blank_bias.item() == 0
    state['model_state'].pop('encoder.block1.0.weight')
    torch.save(state, path)
    with pytest.raises(RuntimeError, match='Missing key'):
        load_model_from_checkpoint(path, device='cpu')


def test_prior_bias_checkpoint_round_trip(tmp_path):
    config = TrainingConfig(tmp_path / 'data', tmp_path / 'run', architecture=ADAPTIVE_SURFACE_PROTO_ARCHITECTURE)
    state = checkpoint(config)
    state['model_state']['all_blank_bias'] = torch.tensor(1.25)
    path = tmp_path / 'model.pt'
    torch.save(state, path)
    assert load_model_from_checkpoint(path, device='cpu').model.all_blank_bias.item() == 1.25


def test_historical_proto_checkpoint_with_old_settings_loads(tmp_path):
    config = TrainingConfig(tmp_path / 'data', tmp_path / 'run', architecture=ADAPTIVE_SURFACE_PROTO_ARCHITECTURE)
    state = checkpoint(config)
    for name in ('supervision_strategy', 'reference_policy', 'consistency_weight'):
        state['config']['prototype'].pop(name)
    path = tmp_path / 'legacy-settings.pt'
    torch.save(state, path)
    assert TrainingConfig.from_checkpoint(state['config']).prototype['supervision_strategy'] == 'sampled_pairs'
    assert isinstance(load_model_from_checkpoint(path, device='cpu').model, AdaptiveSurfaceProtoNet)


def test_historical_direct_capped_checkpoint_loads_for_inference(tmp_path):
    config = TrainingConfig(tmp_path / 'data', tmp_path / 'run', architecture=ADAPTIVE_SURFACE_PROTO_ARCHITECTURE,
                            prototype={'supervision_strategy': 'direct_prototypes', 'max_pairs_per_board': 0,
                                       'weights': {'metric': 0}})
    state = checkpoint(config)
    state['config']['prototype'].pop('reference_policy')
    state['config']['prototype']['reference_limit'] = 7
    path = tmp_path / 'capped.pt'
    torch.save(state, path)
    assert isinstance(load_model_from_checkpoint(path, device='cpu').model, AdaptiveSurfaceProtoNet)
