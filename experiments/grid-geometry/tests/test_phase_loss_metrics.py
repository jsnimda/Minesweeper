"""Nine-channel loss and streaming boundary metric contracts."""

import math

import pytest
import torch
import torch.nn.functional as F

from grid_geometry.training.loss import phase_loss
from grid_geometry.training.metrics import TargetMetrics
from grid_geometry.training.train import Config


def test_soft_boundary_balancing_and_total_composition():
    logits = torch.zeros((1, 9, 1, 3), requires_grad=True)
    with torch.no_grad():
        logits[:, 5:9, :, 0] = 2.
        logits[:, 5:9, :, 1:] = -1.
    target = torch.zeros_like(logits)
    target[:, 0:4] = .5
    target[:, 4] = .25
    target[:, 5:9, :, 0] = .25
    known = torch.ones((1, 1, 3), dtype=torch.bool)
    loss = phase_loss(logits, target, known, known, occupancy_weight=2., boundary_weight=3.)
    support = F.binary_cross_entropy_with_logits(torch.tensor(2.), torch.tensor(.25))
    background = F.binary_cross_entropy_with_logits(torch.tensor(-1.), torch.tensor(0.))
    assert loss.phase.item() == pytest.approx(.25)
    assert loss.occupancy.item() == pytest.approx(math.log(2))
    assert loss.boundary.item() == pytest.approx(((support + background) / 2).item())
    assert loss.total.item() == pytest.approx(loss.phase.item() + 2 * loss.occupancy.item() + 3 * loss.boundary.item())
    loss.total.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[:, 5:9].abs().sum() > 0


@pytest.mark.parametrize("target_value,known_value", [(0., True), (.25, True), (0., False)])
def test_boundary_missing_regions_and_empty_known(target_value, known_value):
    logits = torch.zeros((1, 9, 2, 2), requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, 5:9] = target_value
    known = torch.full((1, 2, 2), known_value, dtype=torch.bool)
    loss = phase_loss(logits, target, known, known)
    assert loss.boundary.item() == pytest.approx(math.log(2) if known_value else 0.)
    loss.total.backward()
    assert torch.isfinite(logits.grad).all()
    if not known_value:
        assert not logits.grad.any()


@pytest.mark.parametrize("value", [-1., float("nan"), float("inf"), True])
def test_invalid_boundary_weight(value):
    logits = torch.zeros(1, 9, 1, 1)
    mask = torch.ones(1, 1, 1, dtype=torch.bool)
    with pytest.raises(ValueError, match="boundary_weight"):
        phase_loss(logits, logits, mask, mask, boundary_weight=value)
    with pytest.raises(ValueError, match="boundary_weight"):
        TargetMetrics(boundary_weight=value)
    with pytest.raises(ValueError, match="boundary_weight"):
        Config("dataset", "run", boundary_weight=value)


def test_epoch_aggregation_matches_loss_and_batch_partition():
    logits = torch.tensor([[[[0., 0.]]] * 9, [[[1., -2.]]] * 9, [[[-1., .5]]] * 9])
    target = torch.zeros_like(logits)
    target[0, 5, 0, 0] = .25
    target[1, 6, 0, 0] = .8
    target[1, 7, 0, 1] = .9
    phase = torch.tensor([[[True, False]], [[True, False]], [[False, False]]])
    known = torch.tensor([[[True, False]], [[True, True]], [[False, True]]])
    positive = torch.tensor([True, True, False])
    results = []
    for batches in ((slice(None),), (slice(0, 1), slice(1, 3))):
        metrics = TargetMetrics(occupancy_weight=2., boundary_weight=3.)
        for batch in batches:
            metrics.update(logits[batch], target[batch], phase[batch], known[batch], positive[batch])
        results.append(metrics.compute())
    full = phase_loss(logits, target, phase, known, 2., 3.)
    for result in results:
        assert result["all"]["boundary_loss"] == pytest.approx(full.boundary.item())
        assert result["all"]["loss"] == pytest.approx(full.total.item())
        assert result["all"]["boundary_support_count"] == 3
    for key in ("boundary_loss", "boundary_support_loss", "boundary_background_loss", "loss"):
        assert results[0]["all"][key] == pytest.approx(results[1]["all"][key])
    assert results[0]["negative"]["phase_loss"] is None
    assert results[0]["negative"]["boundary_support_loss"] is None
    assert results[0]["negative"]["boundary_background_loss"] is not None


def test_boundary_side_order_thresholds_and_undefined_groups():
    logits = torch.full((1, 9, 1, 2), -10.)
    target = torch.zeros_like(logits)
    target[0, 5, 0, 0] = .5
    target[0, 6, 0, 0] = .5
    target[0, 7, 0, 0] = .5
    logits[0, 5, 0, 0] = 0.
    logits[0, 6, 0, 1] = 0.
    logits[0, 8, 0, 0] = 0.
    known = torch.tensor([[[True, False]]])
    metrics = TargetMetrics()
    metrics.update(logits, target, torch.zeros_like(known), known, torch.tensor([True]))
    result = metrics.compute()
    sides = result["all"]["boundary_sides"]
    assert sides["left"] == {"precision": 1., "recall": 1.}
    assert sides["right"] == {"precision": None, "recall": 0.}
    assert sides["top"] == {"precision": None, "recall": 0.}
    assert sides["bottom"] == {"precision": 0., "recall": None}
    assert result["all"]["boundary_precision"] == .5
    assert result["all"]["boundary_recall"] == pytest.approx(1 / 3)
    assert result["all"]["boundary_iou"] == .25
    assert result["all"]["boundary_f1"] == .4
    assert result["all"]["fitness"] is None
    assert result["negative"]["boundary_loss"] is None
    assert result["negative"]["boundary_precision"] is None


def test_loss_rejects_old_shape_and_computes_float32():
    mask = torch.ones(1, 1, 1, dtype=torch.bool)
    with pytest.raises(ValueError, match="9"):
        phase_loss(torch.zeros(1, 5, 1, 1), torch.zeros(1, 5, 1, 1), mask, mask)
    logits = torch.zeros(1, 9, 1, 1, dtype=torch.float16, requires_grad=True)
    result = phase_loss(logits, torch.zeros_like(logits), mask, mask)
    assert result.total.dtype == result.boundary.dtype == torch.float32
    result.total.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize('x,y,expected', [(1., 1., 1.), (0., 1., .5), (-1., -1., 0.)])
def test_fitness_phase_quality_penalizes_undefined(x, y, expected):
    target = torch.zeros(1, 9, 1, 2)
    target[:, 0] = target[:, 2] = target[:, 4] = target[:, 5] = 1.
    logits = torch.full_like(target, -10.)
    logits[:, :4] = 0.
    logits[:, 0] = x
    logits[:, 2] = y
    logits[:, 4:6] = 10.
    known = torch.ones(1, 1, 2, dtype=torch.bool)
    metrics = TargetMetrics()
    metrics.update(logits, target, known, known, torch.tensor([True]))
    result = metrics.compute()['all']
    assert result['phase_quality'] == pytest.approx(expected, abs=1e-7)
    assert result['iou'] == result['boundary_f1'] == result['boundary_iou'] == 1.
    assert result['fitness'] == pytest.approx((expected + 2) / 3)


def test_fitness_zero_boundary_prediction_and_empty_union():
    logits = torch.full((1, 9, 1, 1), -10.)
    target = torch.zeros_like(logits)
    target[:, 5] = 1.
    known = torch.ones(1, 1, 1, dtype=torch.bool)
    metrics = TargetMetrics()
    metrics.update(logits, target, known, known, torch.tensor([True]))
    result = metrics.compute()['all']
    assert result['boundary_precision'] is None
    assert result['boundary_iou'] == result['boundary_f1'] == 0.
    metrics = TargetMetrics()
    metrics.update(logits, torch.zeros_like(target), known, known, torch.tensor([True]))
    result = metrics.compute()['all']
    assert result['boundary_iou'] is None and result['boundary_f1'] is None
    assert result['fitness'] is None
