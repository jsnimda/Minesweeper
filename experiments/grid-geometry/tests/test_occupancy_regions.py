"""Numerical contracts for regional occupancy loss and streaming metrics."""

import pytest
import torch
import torch.nn.functional as F

from grid_geometry.training.loss import phase_loss
from grid_geometry.training.metrics import TargetMetrics


def test_balanced_loss_fractional_targets_gradients_and_legacy():
    logits = torch.zeros(1, 9, 1, 5, requires_grad=True)
    with torch.no_grad():
        logits[0, 4, 0] = torch.tensor([2., -1., 1., 0., 5.])
    target = torch.zeros_like(logits)
    target[0, 4, 0] = torch.tensor([.25, .75, .5, 1., 0.])
    known = torch.tensor([[[True, True, True, True, False]]])
    critical = torch.tensor([[[True, False, False, False, False]]])
    phase = torch.zeros_like(known)
    balanced = phase_loss(logits, target, phase, known, 2., 3., critical_mask=critical,
                          occupancy_objective='balanced_bce')
    legacy = phase_loss(logits, target, phase, known, 2., 3.)
    raw = F.binary_cross_entropy_with_logits(logits[0, 4, 0], target[0, 4, 0], reduction='none')
    assert balanced.occupancy.item() == pytest.approx(((raw[0] + raw[1:4].mean()) / 2).item())
    assert legacy.occupancy.item() == pytest.approx(raw[:4].mean().item())
    assert balanced.phase.item() == legacy.phase.item()
    assert balanced.boundary.item() == legacy.boundary.item()
    assert balanced.total.item() == pytest.approx(balanced.phase.item() + 2 * balanced.occupancy.item() + 3 * balanced.boundary.item())
    balanced.occupancy.backward()
    expected = (torch.sigmoid(logits.detach()[0, 4, 0]) - target[0, 4, 0]) * torch.tensor([.5, 1/6, 1/6, 1/6, 0.])
    assert torch.allclose(logits.grad[0, 4, 0], expected)
    assert not logits.grad[:, :4].any() and not logits.grad[:, 5:].any()


@pytest.mark.parametrize('region', ['critical', 'noncritical', 'empty'])
def test_single_or_empty_region(region):
    logits = torch.ones(1, 9, 1, 2, dtype=torch.float16, requires_grad=True)
    target = torch.zeros_like(logits)
    known = torch.full((1, 1, 2), region != 'empty', dtype=torch.bool)
    critical = known.clone() if region == 'critical' else torch.zeros_like(known)
    loss = phase_loss(logits, target, torch.zeros_like(known), known, critical_mask=critical,
                      occupancy_objective='balanced_bce')
    expected = F.softplus(torch.tensor(1.)).item() if region != 'empty' else 0.
    assert loss.occupancy.item() == pytest.approx(expected)
    assert loss.occupancy.dtype == torch.float32
    loss.occupancy.backward()
    assert torch.isfinite(logits.grad).all()
    if region == 'empty':
        assert not logits.grad.any()
    metrics = TargetMetrics(occupancy_objective='balanced_bce')
    metrics.update(logits.detach(), target, torch.zeros_like(known), known, torch.tensor([True]), critical_mask=critical)
    values = metrics.compute()['all']
    if region == 'empty':
        assert values['occupancy_loss'] is None
    else:
        assert values['occupancy_loss'] == pytest.approx(expected)


def test_invalid_and_missing_masks_and_objectives():
    logits = torch.zeros(1, 9, 1, 2)
    known = torch.tensor([[[True, False]]])
    bad_masks = [torch.ones(1, 1, 1, dtype=torch.bool), torch.ones_like(known), known.float()]
    for mask in bad_masks:
        with pytest.raises(ValueError):
            phase_loss(logits, logits, known, known, critical_mask=mask, occupancy_objective='balanced_bce')
        with pytest.raises(ValueError):
            TargetMetrics().update(logits, logits, known, known, torch.tensor([True]), critical_mask=mask)
    with pytest.raises(ValueError, match='requires critical_mask'):
        phase_loss(logits, logits, known, known, occupancy_objective='balanced_bce')
    with pytest.raises(ValueError, match='requires critical_mask'):
        TargetMetrics(occupancy_objective='balanced_bce').update(logits, logits, known, known, torch.tensor([True]))
    with pytest.raises(ValueError, match='occupancy_objective'):
        TargetMetrics(occupancy_objective='invalid')
    with pytest.raises(ValueError, match='occupancy_objective'):
        phase_loss(logits, logits, known, known, occupancy_objective='invalid')
    metrics = TargetMetrics()
    metrics.update(logits, logits, known, known, torch.tensor([True]))
    assert metrics.compute()['all']['occupancy_regions']['critical'] is None
    with pytest.raises(ValueError, match='consistently'):
        metrics.update(logits, logits, known, known, torch.tensor([True]), critical_mask=known)


def test_streamed_regional_metrics_and_objective_match_full_split():
    logits = torch.zeros(3, 9, 1, 2)
    logits[:, 4, 0] = torch.tensor([[1., -1.], [-1., 1.], [-1., 10.]])
    target = torch.zeros_like(logits)
    target[:, 4, 0] = torch.tensor([[1., .5], [0., .25], [0., 1.]])
    known = torch.tensor([[[True, True]], [[True, True]], [[True, False]]])
    critical = torch.tensor([[[True, False]], [[False, False]], [[True, False]]])
    phase = torch.zeros_like(known)
    positive = torch.tensor([True, True, False])
    metrics = TargetMetrics(occupancy_weight=2., boundary_weight=3., occupancy_objective='balanced_bce')
    for batch in (slice(0, 1), slice(1, 3)):
        metrics.update(logits[batch], target[batch], phase[batch], known[batch], positive[batch], critical_mask=critical[batch])
    result = metrics.compute()
    all_metrics = result['all']
    regions = all_metrics['occupancy_regions']
    assert {k: regions['critical'][k] for k in ('tp', 'fp', 'fn', 'tn')} == dict(tp=1, fp=0, fn=0, tn=1)
    assert {k: regions['noncritical'][k] for k in ('tp', 'fp', 'fn', 'tn')} == dict(tp=0, fp=1, fn=1, tn=1)
    assert regions['critical']['precision'] == regions['critical']['recall'] == regions['critical']['iou'] == 1.
    assert regions['noncritical']['precision'] == regions['noncritical']['recall'] == regions['noncritical']['iou'] == 0.
    assert regions['whole']['pixels'] == 5 and regions['critical']['pixels'] == 2 and regions['noncritical']['pixels'] == 3
    assert all_metrics['occupancy_confusion'] == dict(tp=1, fp=1, fn=1, tn=2)
    assert all_metrics['iou'] == pytest.approx(1 / 3)
    raw = F.binary_cross_entropy_with_logits(logits[:, 4], target[:, 4], reduction='none')
    assert regions['critical']['bce_sum'] == pytest.approx(raw[critical].sum().item())
    assert regions['noncritical']['bce_mean'] == pytest.approx(raw[known & ~critical].mean().item())
    full = phase_loss(logits, target, phase, known, 2., 3., critical_mask=critical, occupancy_objective='balanced_bce')
    assert all_metrics['occupancy_balanced_bce'] == pytest.approx(full.occupancy.item())
    assert all_metrics['occupancy_loss'] == pytest.approx(full.occupancy.item())
    assert all_metrics['loss'] == pytest.approx(full.total.item())
    assert result['negative']['occupancy_regions']['noncritical']['iou'] is None
    assert result['negative']['occupancy_regions']['noncritical']['bce_mean'] is None
    legacy = TargetMetrics(2., 3.)
    legacy.update(logits, target, phase, known, positive, critical_mask=critical)
    historical = legacy.compute()['all']
    assert historical['occupancy_loss'] == pytest.approx(raw[known].mean().item())
    assert historical['boundary_sides'] == all_metrics['boundary_sides']
    assert historical['boundary_loss'] == pytest.approx(all_metrics['boundary_loss'])


def test_classification_threshold_includes_half():
    logits = torch.zeros(1, 9, 1, 1)
    target = torch.zeros_like(logits)
    target[:, 4] = .5
    mask = torch.ones(1, 1, 1, dtype=torch.bool)
    metrics = TargetMetrics()
    metrics.update(logits, target, ~mask, mask, torch.tensor([True]), critical_mask=mask)
    assert metrics.compute()['all']['occupancy_regions']['critical']['tp'] == 1
