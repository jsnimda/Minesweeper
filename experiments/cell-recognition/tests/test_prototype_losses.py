from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from cell_recognition.models.adaptive_surface_proto import AdaptiveSurfaceProtoNet
from cell_recognition.prototype_losses import PrototypeLossWeights, prototype_loss


def fixture(n=6, dtype=torch.float32):
    torch.manual_seed(19)
    model = AdaptiveSurfaceProtoNet().to(dtype=dtype)
    embeddings = torch.rand(n, 128, dtype=dtype, requires_grad=True)
    features = model.encode_surface(embeddings)
    content = torch.tensor(([1, 0, 9, 2, 0, 10] * ((n + 5) // 6))[:n])
    surface = torch.tensor(([1, 1, 0, 1, 0, 0] * ((n + 5) // 6))[:n])
    valid = torch.ones(n, dtype=torch.bool)
    offsets = torch.tensor([0, n])
    output = model.classify_features(features, model.classify_content(embeddings), offsets, valid)
    return model, output, features, surface, content, valid, offsets, embeddings


def run(data, **kwargs):
    model, output, features, surface, content, valid, offsets, _ = data
    return prototype_loss(model, output, features, surface, content, valid, valid, offsets, **kwargs)


def test_classification_masks_weights_and_direct_pass1_supervision():
    data = list(fixture())
    model, output, features, surface, content, valid, offsets, _ = data
    pass1 = torch.tensor([[4., -4.]] * 6, requires_grad=True)
    pass2 = torch.tensor([[-4., 4.]] * 6, requires_grad=True)
    data[1] = output._replace(pass1_surface_logits=pass1, surface_logits=pass2)
    data[5] = torch.tensor([True, True, False, True, False, False])
    # Only revealed cells remain, where Pass 2 is correct but Pass 1 is wrong.
    weights = PrototypeLossWeights(content=0, pass1_surface=1, pass2_surface=1, local_surface=0, relation=0, metric=0)
    result = run(data, weights=weights, max_pairs_per_board=0)
    assert result.content.count == result.pass1_surface.count == 3
    torch.testing.assert_close(result.pass1_surface.mean, F.cross_entropy(pass1[data[5]], surface[data[5]]))
    assert result.pass1_surface.mean > 7 and result.pass2_surface.mean < 0.01
    torch.testing.assert_close(result.loss, result.pass1_surface.mean + result.pass2_surface.mean)
    result.loss.backward()
    assert pass1.grad.abs().sum() > 0
    assert pass1.grad[~data[5]].abs().sum() == 0


def test_separate_masks_and_ignored_invalid_targets():
    model, output, features, surface, content, valid, offsets, _ = fixture()
    surface[1] = -1
    content[2] = -1
    surface_valid = torch.tensor([True, False, True, True, True, True])
    valid[2] = False
    result = prototype_loss(model, output, features, surface, content, surface_valid, valid, offsets, max_pairs_per_board=8)
    assert result.content.count == 5 and result.pass1_surface.count == 4
    assert 1 not in result.pair_indices and 2 not in result.pair_indices


def test_pair_sampling_balance_bounds_board_isolation_and_reproducibility():
    data = list(fixture(12))
    data[6] = torch.tensor([0, 6, 12])
    a = run(data, max_pairs_per_board=20, seed=7)
    b = run(data, max_pairs_per_board=20, seed=7)
    assert torch.equal(a.pair_indices, b.pair_indices)
    assert torch.equal(a.relation_targets, b.relation_targets)
    assert len(a.pair_indices) == 40
    assert (a.pair_indices[:, 0] != a.pair_indices[:, 1]).all()
    assert ((a.pair_indices[:, 0] < 6) == (a.pair_indices[:, 1] < 6)).all()
    assert torch.equal(a.pair_targets.bool(), data[3][a.pair_indices[:, 0]] == data[3][a.pair_indices[:, 1]])
    assert a.pair_targets.sum() == 20
    assert a.relation_targets.sum() * 2 == a.relation.count
    assert set(a.relation_kinds.tolist()) == {0, 1, 2}


def test_metric_values_and_relation_zero_logits():
    data = list(fixture())
    model = data[0]
    with torch.no_grad():
        for p in model.relation.parameters():
            p.zero_()
    result = run(data, max_pairs_per_board=16)
    z = F.normalize(data[2], dim=1)
    distance = (z[result.pair_indices[:, 0]] - z[result.pair_indices[:, 1]]).norm(dim=1)
    expected = torch.where(result.pair_targets.bool(), distance.square(), (1 - distance).clamp_min(0).square())
    torch.testing.assert_close(result.metric.sum, expected.sum())
    torch.testing.assert_close(result.relation.mean, torch.tensor(2.).log())
    expected_total = (result.content.mean + result.pass1_surface.mean + result.pass2_surface.mean
                      + .25 * result.local_surface.mean + .5 * result.relation.mean + .25 * result.metric.mean)
    torch.testing.assert_close(result.loss, expected_total)


def test_missing_supervision_singleton_single_surface_and_disabled_pass2():
    data = list(fixture(1))
    result = run(data, supervise_pass2=False)
    assert result.pass2_surface.count == 0 and result.pass2_surface.mean is None
    assert result.metric.count == result.relation.count == 0
    data[5] = torch.zeros(1, dtype=torch.bool)
    empty = run(data)
    assert all(getattr(empty, name).count == 0 for name in ('content', 'pass1_surface', 'pass2_surface', 'local_surface', 'relation', 'metric'))
    assert empty.loss == 0
    data = list(fixture())
    data[3] = torch.ones(6, dtype=torch.long)
    single = run(data, max_pairs_per_board=8)
    assert single.pair_targets.all() and single.relation_targets.all()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_finite_gradients_and_float32_loss(dtype):
    data = fixture(dtype=dtype)
    result = run(data, max_pairs_per_board=16)
    assert result.loss.dtype == torch.float32 and torch.isfinite(result.loss)
    result.loss.backward()
    assert torch.isfinite(data[-1].grad).all()
    for module in (data[0].content_projection, data[0].surface_projection, data[0].relation):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


def test_reference_means_use_ground_truth_groups_and_exclude_target():
    # Capture relation inputs to verify target-to-mean uses the other cell,
    # even if model predictions claim every cell is a digit.
    data = list(fixture(2))
    data[3] = torch.tensor([1, 1])
    data[4] = torch.tensor([0, 0])
    data[2] = torch.zeros(2, 64, requires_grad=True)
    with torch.no_grad():
        data[2][0, 0] = 1
        data[2][1, 1] = 1
    seen = []
    handle = data[0].relation.register_forward_pre_hook(lambda _, args: seen.append(args[0].detach()))
    result = run(data, max_pairs_per_board=2)
    handle.remove()
    assert (result.relation_targets == 1).all()
    assert 1 in result.relation_kinds
    # Every cell-to-mean difference must be |e0-e1|, not half that distance.
    difference = seen[-1][result.relation_kinds == 1]
    torch.testing.assert_close(difference[:, :2], torch.ones_like(difference[:, :2]))
