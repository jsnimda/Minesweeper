from contextlib import nullcontext

import numpy as np
import pytest
import torch
import tqdm.auto

from grid_geometry.dataset.targets import CRITICAL_REGION_DEFINITION
from grid_geometry.evaluation import evaluate as module
from grid_geometry.evaluation.reporting import target_prediction_summary
from grid_geometry.training.train import checkpoint_occupancy_objective


@pytest.mark.parametrize("progress", [True, False])
@pytest.mark.parametrize("objective", ["masked_bce", "balanced_bce"])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")),
])
def test_evaluate_forwards_critical_mask_and_resolves_loss(monkeypatch, objective, device, progress):
    class Sample:
        image = torch.zeros(3, 1, 2)
        targets = torch.zeros(9, 1, 2)
        phase_mask = torch.zeros(1, 2, dtype=torch.bool)
        occupancy_mask = torch.ones(1, 2, dtype=torch.bool)
        metadata = {'sample_id': 'one', 'geometry': None}
        calls = 0

        @property
        def critical_mask(self):
            self.calls += 1
            return torch.tensor([[True, False]])

    sample = Sample()
    class Dataset:
        def __init__(self, *args, **kwargs): pass
        def __len__(self): return 1
        def load_sample(self, index): return sample

    class Model:
        def to(self, device): return self
        def eval(self): return self
        def __call__(self, image):
            assert image.device.type == device
            logits = torch.zeros(1, 9, 1, 2, device=image.device)
            logits[:, 4, 0, 0] = 2
            return logits

    config = {'occupancy_weight': 1., 'boundary_weight': 1.}
    if objective == 'balanced_bce':
        config['occupancy_objective'] = objective
    state = {'config': config}
    monkeypatch.setattr(module, 'PhaseDataset', Dataset)
    monkeypatch.setattr(module.torch, 'load', lambda *args, **kwargs: state)
    monkeypatch.setattr(module, 'load_checkpoint_model', lambda state: Model())
    update = module.TargetMetrics.update
    metric_devices = []

    def checked_update(self, logits, targets, phase_mask, occupancy_mask, positive, *, critical_mask):
        tensors = (logits, targets, phase_mask, occupancy_mask, positive, critical_mask)
        assert all(tensor.device == logits.device for tensor in tensors)
        assert logits.device.type == device
        metric_devices.append(logits.device.type)
        return update(
            self, logits, targets, phase_mask, occupancy_mask, positive,
            critical_mask=critical_mask,
        )

    compact = module.compact_local_record

    def checked_local_recognition(metadata, fields, known_mask):
        assert metric_devices == [device]
        assert isinstance(fields, torch.Tensor)
        assert fields.device.type == device
        assert fields.shape == (1, 9, 1, 2)
        np.testing.assert_allclose(fields[0, 4].cpu().numpy(), [[torch.sigmoid(torch.tensor(2.)).item(), .5]])
        return compact(metadata, fields, known_mask)

    monkeypatch.setattr(module.TargetMetrics, "update", checked_update)
    monkeypatch.setattr(module, "compact_local_record", checked_local_recognition)
    def forbidden(*args, **kwargs):
        raise AssertionError("local evaluation must not reconstruct a global rectangle")
    monkeypatch.setattr(module, "global_record", forbidden)
    monkeypatch.setattr(module, "local_recognition", forbidden)
    monkeypatch.setattr(module, "decode_phase", forbidden)
    monkeypatch.setattr(module, "validate_phase", forbidden)
    progress_calls = []

    def observation_progress(indices, *, desc, unit, disable):
        progress_calls.append((list(indices), desc, unit, disable))
        return nullcontext(indices)

    monkeypatch.setattr(tqdm.auto, "tqdm", observation_progress)
    report = module.evaluate("checkpoint", "dataset", device=device, progress=progress)
    assert progress_calls == [([0], "val observations", "observation", not progress)]
    assert metric_devices == [device]
    assert "global_geometry_single_crop" not in report
    assert "local_boundaries" in report and "local_boundaries" in report["records"][0]
    assert "global" not in report["records"][0]
    result = report['target_metrics']['all']
    assert sample.calls == 1
    assert result['occupancy_objective'] == objective
    assert result['occupancy_regions']['critical']['pixels'] == 1
    assert result['occupancy_balanced_bce'] == pytest.approx(
        torch.nn.functional.softplus(torch.tensor([2., 0.])).mean().item(),
        rel=1e-5,
    )
    assert result["occupancy_confusion"] == {"tp": 0, "fp": 2, "fn": 0, "tn": 0}
    expected = (result['occupancy_balanced_bce'] if objective == 'balanced_bce'
                else result['occupancy_regions']['whole']['bce_mean'])
    assert result['occupancy_loss'] == pytest.approx(expected)
    assert result['loss'] == pytest.approx((result['phase_loss'] or 0.) + result['occupancy_loss'] + result['boundary_loss'])


def test_objective_metadata_validation():
    assert checkpoint_occupancy_objective({'config': {}}) == 'masked_bce'
    state = {'config': {'occupancy_objective': 'balanced_bce'},
             'supervision': {'occupancy_objective': 'balanced_bce', 'critical_region': CRITICAL_REGION_DEFINITION}}
    assert checkpoint_occupancy_objective(state) == 'balanced_bce'
    state['supervision']['occupancy_objective'] = 'masked_bce'
    with pytest.raises(ValueError): checkpoint_occupancy_objective(state)
    with pytest.raises(ValueError): checkpoint_occupancy_objective({'config': {'occupancy_objective': 'invalid'}})


def test_reporting_missing_and_present_regions():
    old = target_prediction_summary({'target_metrics': {'all': {}}})
    assert old['occupancy_regions']['critical']['iou'] is None
    assert old['occupancy_objective'] is None
    new = target_prediction_summary({'target_metrics': {'all': {
        'occupancy_objective': 'balanced_bce', 'occupancy_balanced_bce': .3,
        'occupancy_regions': {'critical': {'pixels': 2, 'iou': .5}},
    }}})
    assert new['occupancy_regions']['critical']['iou'] == .5
    assert new['occupancy_regions']['noncritical']['iou'] is None
    assert new['occupancy_balanced_bce'] == .3
