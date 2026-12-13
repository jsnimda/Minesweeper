import torch
from torch.nn import functional as F

from cell_recognition.prototype_losses import direct_prototype_loss, PrototypeLossWeights
from test_prototype_losses import fixture


def calculate(data, **kw):
    model, output, features, surface, content, valid, offsets, _ = data
    return direct_prototype_loss(model, output, features, surface, content, valid, valid, offsets, **kw)


def test_references_masks_determinism_and_cap():
    data = list(fixture(240))
    data[6] = torch.tensor([0, 120, 240])
    data[5][5] = False
    a = calculate(data, seed=4)
    b = calculate(data, seed=4)
    assert torch.equal(a.reference_mask, b.reference_mask)
    assert not torch.equal(a.reference_mask, calculate(data, seed=5).reference_mask)
    expected = torch.stack(((data[3] == 1) & (data[4] >= 1) & (data[4] <= 8),
                            (data[3] == 1) & (data[4] == 0),
                            (data[3] == 0) & (data[4] == 0)), 1) & data[5][:, None]
    assert (a.reference_mask <= expected).all()
    assert all((a.reference_mask[start:end].sum(0) <= 32).all() for start, end in ((0, 120), (120, 240)))
    assert not a.cell_valid[5].any()
    assert torch.equal(a.cell_targets, (data[3][:, None] == torch.tensor([1, 1, 0])))
    assert torch.equal(a.consistency_targets, torch.tensor([[True, False, False]]).expand(2, 3))


def test_singletons_missing_groups_and_board_isolation():
    data = list(fixture(4))
    data[3] = torch.tensor([1, 1, 0, 0])
    data[4] = torch.tensor([1, 0, 0, 9])
    data[6] = torch.tensor([0, 1, 4])
    result = calculate(data)
    assert not result.cell_valid[0].any()
    assert torch.equal(result.cell_valid[1], torch.tensor([False, False, True]))
    assert torch.equal(result.cell_valid[2], torch.tensor([False, True, False]))
    assert torch.equal(result.cell_valid[3], torch.tensor([False, True, True]))
    assert torch.equal(result.consistency_valid, torch.tensor([[False, False, False], [False, False, True]]))
    assert result.metric.count == 0 and result.metric.mean is None


def slow_relation(model, features, result, surface, offsets):
    z = F.normalize(features.float(), dim=1)
    cell_values, cell_labels, consistency_values, consistency_labels = [], [], [], []
    for board in range(len(offsets) - 1):
        start, end = offsets[board:board + 2]
        pools = [[i for i in range(start, end) if result.reference_mask[i, g]] for g in range(3)]
        for i in range(start, end):
            for g in range(3):
                if result.cell_valid[i, g]:
                    refs = [j for j in pools[g] if j != i]
                    diff = (z[i] - z[refs].mean(0)).abs()
                    cell_values.append(model.relation(diff).squeeze())
                    cell_labels.append(float(surface[i] == (1, 1, 0)[g]))
        for left, right in ((0, 1), (0, 2), (1, 2)):
            if pools[left] and pools[right]:
                diff = (z[pools[left]].mean(0) - z[pools[right]].mean(0)).abs()
                consistency_values.append(model.relation(diff).squeeze())
                consistency_labels.append(float((1, 1, 0)[left] == (1, 1, 0)[right]))
    def reduce(values, labels):
        if not values:
            return z.sum() * 0
        labels = torch.tensor(labels)
        losses = F.binary_cross_entropy_with_logits(torch.stack(values), labels, reduction='none')
        return (losses[labels == 0].mean() + losses[labels == 1].mean()) / 2 if labels.min() != labels.max() else losses.mean()
    return reduce(cell_values, cell_labels), reduce(consistency_values, consistency_labels)


def test_vectorized_objective_and_gradients_match_reference():
    data = list(fixture(18))
    data[6] = torch.tensor([0, 6, 18])
    data[5][4] = False
    result = calculate(data, seed=12)
    expected_cell, expected_consistency = slow_relation(data[0], data[2], result, data[3], data[6].tolist())
    torch.testing.assert_close(result.cell_relation.mean, expected_cell)
    torch.testing.assert_close(result.consistency.mean, expected_consistency)
    params = (data[2], *data[0].relation.parameters())
    actual_grad = torch.autograd.grad(result.relation.mean, params, retain_graph=True)
    expected_grad = torch.autograd.grad(expected_cell + expected_consistency, params)
    for actual, expected in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-5)
        assert torch.isfinite(actual).all()


def test_bounded_cpu_optimization():
    torch.manual_seed(7)
    data = list(fixture(12))
    # Optimize leaf embeddings and relation network with fixed classification outputs.
    data[2] = torch.randn(12, 64, requires_grad=True)
    data[1] = data[1]._replace(**{name: getattr(data[1], name).detach() for name in
        ('content_logits', 'pass1_surface_logits', 'surface_logits', 'local_surface_logits')})
    optimizer = torch.optim.Adam([data[2], *data[0].relation.parameters()], lr=0.01)
    weights = PrototypeLossWeights(content=0, pass1_surface=0, pass2_surface=0, local_surface=0, relation=1, metric=0)
    initial = calculate(data, weights=weights).loss.item()
    for _ in range(15):
        optimizer.zero_grad()
        loss = calculate(data, weights=weights).loss
        loss.backward()
        assert torch.isfinite(data[2].grad).all()
        optimizer.step()
    assert calculate(data, weights=weights).loss.item() < initial * 0.8


def test_separate_masks_classification_and_empty_references():
    from cell_recognition.prototype_losses import prototype_loss
    data = list(fixture(6))
    model, output, features, surface, content, valid, offsets, _ = data
    surface_valid = torch.tensor([False, True, True, True, True, True])
    valid[1] = False
    content[1] = -1
    surface[0] = -1
    content[2:] = 9  # Surface-supervised queries, but no eligible references.
    direct = direct_prototype_loss(model, output, features, surface, content, surface_valid, valid, offsets)
    baseline = prototype_loss(model, output, features, surface, content, surface_valid, valid, offsets, max_pairs_per_board=0)
    for name in ('content', 'pass1_surface', 'pass2_surface', 'local_surface'):
        assert getattr(direct, name).count == getattr(baseline, name).count
        torch.testing.assert_close(getattr(direct, name).sum, getattr(baseline, name).sum)
    assert direct.relation.count == 0 and not direct.reference_mask.any()
    assert torch.isfinite(direct.loss)


def test_float32_loss_with_low_precision_features():
    for dtype in (torch.float16, torch.bfloat16):
        data = fixture(6, dtype=dtype)
        result = calculate(data)
        assert result.loss.dtype == torch.float32 and torch.isfinite(result.loss)
        result.loss.backward()
        assert torch.isfinite(data[-1].grad).all()


def test_reference_limit_and_consistency_weight():
    data = fixture(36)
    model, output, features, surface, content, valid, offsets, _ = data
    result = direct_prototype_loss(model, output, features, surface, content, valid, valid, offsets,
                                   reference_limit=2, consistency_weight=.3)
    assert (result.reference_mask.sum(0) <= 2).all()
    torch.testing.assert_close(result.relation.mean, result.cell_relation.mean + .3 * result.consistency.mean)
