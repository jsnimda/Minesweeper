import numpy as np
from tests.support.models import lifecycle_for_test_window
from tests.support.recognition import recognition_controller, recognition_session
"""Cell checkpoint loading without training artifacts or inference."""
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from cell_recognition.checkpoints import CHECKPOINT_VERSION, REFERENCE_EXTRACTOR, TORCH_EXTRACTOR
from cell_recognition.config import TrainingConfig
from cell_recognition.dataset.schema import label_contract
from cell_recognition.models import create_model
from cell_recognition.models.architecture import (BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE,
                                                   INDEPENDENT_ARCHITECTURE)
from recognition_lab.recognition.pipeline import Pipeline
from recognition_lab.recognition.state import RecognitionSelection
from recognition_lab.recognition.results import Crop, Detection, GeometryResult, RecognitionResult


def save_checkpoint(path, architecture, extraction=None):
    config = TrainingConfig(dataset_root=str(path.parent / 'missing-dataset'),
                            run_dir=str(path.parent / 'missing-run'), architecture=architecture)
    model_config = asdict(config.model_spec)
    model_config.pop('architecture')
    state = {'checkpoint_version': CHECKPOINT_VERSION, 'kind': 'best', 'run_id': 'test',
             'architecture': architecture, 'model_config': model_config,
             'model_state': create_model(config.model_spec).state_dict(), 'epoch': 1,
             'optimizer_updates': 0, 'best_epoch': 1, 'best_metric': 1.,
             'selection_metric': config.selection_metric, 'history': [{'epoch': 1, 'validation': {}}],
             'config': config.to_dict(), 'labels': label_contract(), 'preprocessing': config.preprocessing,
             'dataset': {'path': str(path.parent / 'missing-dataset')}, 'resolved_device': 'cuda'}
    if extraction is not None:
        state['extraction_implementation'] = extraction
    torch.save(state, path)
    return state


@pytest.mark.parametrize('architecture,filename', [
    (INDEPENDENT_ARCHITECTURE, 'cell_independent_v1.pt'),
    (DUAL_HEAD_ARCHITECTURE, 'cell_dual_head_v1.pt'),
    (BOARD_CONTEXT_ARCHITECTURE, 'cell_board_context_v1.pt'),
    (INDEPENDENT_ARCHITECTURE, 'cell_independent_v1_smoke.pt'),
    (DUAL_HEAD_ARCHITECTURE, 'cell_dual_head_v1_smoke.pt'),
    (BOARD_CONTEXT_ARCHITECTURE, 'cell_board_context_v1_smoke.pt'),
])
@pytest.mark.parametrize('extraction', [None, TORCH_EXTRACTOR])
def test_load_validated_cell_checkpoint(tmp_path, architecture, filename, extraction):
    path = tmp_path / filename
    save_checkpoint(path, architecture, extraction)
    pipeline = Pipeline()
    pipeline.load_cell(path, 'cpu')
    loaded = pipeline.cell
    assert loaded.spec.architecture == architecture
    assert loaded.metadata['architecture'] == architecture and loaded.metadata['epoch'] == 1
    assert loaded.metadata['extraction_implementation'] == (extraction or REFERENCE_EXTRACTOR)
    assert next(loaded.model.parameters()).device.type == 'cpu' and not loaded.model.training
    assert loaded.metadata['resolved_device'] == 'cuda'  # historical, not the current device
    assert pipeline.cell_path == path.resolve() and pipeline.cell_id is not None
    assert pipeline.cell_identity.sha256 and pipeline.cell_identity.parameters == sum(p.numel() for p in loaded.model.parameters())
    assert not (tmp_path / 'missing-dataset').exists()


def test_replacement_failures_and_other_model_state(tmp_path):
    first, second = tmp_path / 'first.pt', tmp_path / 'second.pt'
    save_checkpoint(first, INDEPENDENT_ARCHITECTURE)
    state = save_checkpoint(second, BOARD_CONTEXT_ARCHITECTURE, TORCH_EXTRACTOR)
    pipeline = Pipeline()
    detector, geometry = object(), object()
    pipeline.yolo, pipeline.phase = detector, geometry
    selection = RecognitionSelection()
    detection = Detection('grid', .9, (0, 0, 10, 10))
    grid = GeometryResult(0, Crop((0, 0, 10, 10), False),
                          SimpleNamespace(accepted=True, final_lattice=None,
                                          candidate_geometry=SimpleNamespace(x_edges=[0., 10.], y_edges=[0., 10.])))
    result = RecognitionResult([detection], [grid])
    selection.replace(result)
    snapshot = selection.snapshot
    pipeline.load_cell(first, 'cpu')
    old = pipeline.cell, pipeline.cell_id, pipeline.cell_identity
    pipeline.load_cell(second, 'cpu')
    assert pipeline.cell is not old[0] and pipeline.cell_id != old[1]
    assert pipeline.cell.spec.architecture == BOARD_CONTEXT_ARCHITECTURE
    current = pipeline.cell, pipeline.cell_path, pipeline.cell_id, pipeline.cell_identity
    with pytest.raises(FileNotFoundError):
        pipeline.load_cell(tmp_path / 'missing.pt', 'cpu')
    state['architecture'] = 'unsupported'; torch.save(state, second)
    with pytest.raises(ValueError):
        pipeline.load_cell(second, 'cpu')
    assert (pipeline.cell, pipeline.cell_path, pipeline.cell_id, pipeline.cell_identity) == current
    pipeline.unload_cell()
    assert pipeline.cell is pipeline.cell_path is pipeline.cell_id is pipeline.cell_identity is None
    assert pipeline.yolo is detector and pipeline.phase is geometry
    assert selection.snapshot is snapshot and result.grids[0].accepted_geometry == ([0., 10.], [0., 10.])


def test_device_selection_and_failed_device_preserves_model(tmp_path, monkeypatch):
    path = tmp_path / 'cell.pt'
    save_checkpoint(path, DUAL_HEAD_ARCHITECTURE)
    seen = []
    def resolve(device):
        seen.append(device)
        if device == 'bad':
            raise RuntimeError('device unavailable')
        return 'cpu'
    monkeypatch.setattr('recognition_lab.recognition.pipeline.device_for', resolve)
    pipeline = Pipeline()
    pipeline.load_cell(path, 'auto')
    previous = pipeline.cell, pipeline.cell_id, pipeline.cell_identity
    with pytest.raises(RuntimeError, match='device unavailable'):
        pipeline.load_cell(path, 'bad')
    assert seen == ['auto', 'bad']
    assert (pipeline.cell, pipeline.cell_id, pipeline.cell_identity) == previous


@pytest.mark.parametrize('corruption', ['version', 'extractor', 'weights'])
def test_invalid_checkpoint_preserves_loaded_model(tmp_path, corruption):
    path = tmp_path / 'cell.pt'
    state = save_checkpoint(path, INDEPENDENT_ARCHITECTURE)
    pipeline = Pipeline()
    pipeline.load_cell(path, 'cpu')
    current = pipeline.cell, pipeline.cell_path, pipeline.cell_id, pipeline.cell_identity
    if corruption == 'version':
        state['checkpoint_version'] = -1
    elif corruption == 'extractor':
        state['extraction_implementation'] = 'unsupported'
    else:
        state['model_state'].pop(next(iter(state['model_state'])))
    torch.save(state, path)
    with pytest.raises((ValueError, RuntimeError)):
        pipeline.load_cell(path, 'cpu')
    assert (pipeline.cell, pipeline.cell_path, pipeline.cell_id, pipeline.cell_identity) == current


def test_model_control_uses_captured_device_and_preserves_result(tmp_path):
    path = tmp_path / 'cell.pt'
    save_checkpoint(path, DUAL_HEAD_ARCHITECTURE)
    pipeline = Pipeline()
    result = RecognitionResult([Detection('grid', .9, (0, 0, 10, 10))])
    events = []
    text = lambda value: SimpleNamespace(text=lambda: value)
    def start(action, callback, **kwargs):
        assert kwargs['guard_generation'] is False
        action(lambda *args: None)
        callback(None)
    window = SimpleNamespace(pipeline=pipeline,
                             model_controls=SimpleNamespace(checkpoint_field=lambda key: text(str(path)),
                                                            device=SimpleNamespace(currentText=lambda: 'cpu')),
                             session=recognition_session(np.zeros((20, 32, 3), dtype=np.uint8), result),
                             operations=SimpleNamespace(active=False, current_job=1, start_with_progress=start),
                             update_loaded=lambda: events.append('updated'), log_event=lambda *args: events.append(args))
    window.recognition_controller = recognition_controller(window.session, pipeline, window.operations)
    lifecycle_for_test_window(window).model_action( 'cell', True)
    assert pipeline.cell.spec.architecture == DUAL_HEAD_ARCHITECTURE and window.session.result is result
    assert events[0] == 'updated'
    lifecycle_for_test_window(window).model_action( 'cell', False)
    assert pipeline.cell is None and window.session.result is result
