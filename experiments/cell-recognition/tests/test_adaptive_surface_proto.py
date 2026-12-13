import pytest
import torch
from torch.nn import functional as F

from cell_recognition.models.adaptive_surface_proto import AdaptiveSurfaceProtoNet


def logits(classes):
    result = torch.full((len(classes), 15), -10.)
    result[torch.arange(len(classes)), torch.tensor(classes)] = 10.
    return result


@pytest.mark.parametrize('height,width', [(8, 8), (32, 32), (8, 32), (17, 9)])
def test_resolutions_and_separable_forward(height, width):
    model = AdaptiveSurfaceProtoNet()
    images = torch.rand(3, 3, height, width)
    offsets = torch.tensor([0, 1, 3])
    valid = torch.tensor([True, False, True])
    output = model(images, offsets, valid)
    embeddings = model.encode_cells(images)
    features = model.encode_surface(embeddings)
    content = model.classify_content(embeddings)
    prototypes, membership, available = model.construct_prototypes(features, content, offsets, valid)
    surface, local, matching = model.classify_surface(features, prototypes, available)
    for actual, expected in zip(output, (surface, content, local, matching, membership, available)):
        torch.testing.assert_close(actual, expected)
    assert output.surface_logits.shape == (3, 2)


def test_selection_masks_isolation_and_leave_one_out():
    model = AdaptiveSurfaceProtoNet()
    features = torch.eye(6, 64)
    content = logits([1, 8, 2, 0, 3, 9])
    valid = torch.tensor([True, True, False, True, True, True])
    offsets = torch.tensor([0, 4, 6])
    proto, member, available = model.construct_prototypes(features, content, offsets, valid)
    assert member.tolist() == [True, True, False, False, True, False]
    assert available.tolist() == [True, True, True, True, False, True]
    normalized = F.normalize(features, dim=1)
    torch.testing.assert_close(proto[0], normalized[1])
    torch.testing.assert_close(proto[1], normalized[0])
    torch.testing.assert_close(proto[2], (normalized[0] + normalized[1]) / 2)
    torch.testing.assert_close(proto[5], normalized[4])
    changed = features.clone()
    changed[4:] = 0
    other, _, _ = model.construct_prototypes(changed, content, offsets, valid)
    torch.testing.assert_close(other[:4], proto[:4])


def test_digit_probability_sum_threshold_and_cap():
    model = AdaptiveSurfaceProtoNet()
    features = torch.rand(36, 64)
    probabilities = torch.full((36, 15), 0.001)
    probabilities[:, 0] = torch.linspace(0.049, 0.001, 36)
    probabilities[:, 1:9] = (1 - probabilities[:, :1] - 6 * 0.001) / 8
    _, member, available = model.construct_prototypes(features, probabilities.log(), torch.tensor([0, 36]), torch.ones(36, dtype=torch.bool))
    eligible = probabilities[:, 1:9].sum(1) >= 0.95
    expected = probabilities[:, 1:9].sum(1).topk(32).indices
    assert eligible.sum() >= 32
    assert member.sum() == 32
    assert member[expected].all()
    assert available.all()
    low = logits([0, 1])
    low[0] = 0
    _, selected, _ = model.construct_prototypes(features[:2], low, torch.tensor([0, 2]), torch.ones(2, dtype=torch.bool))
    assert selected.tolist() == [False, True]


def test_missing_references_preserve_local_logits():
    model = AdaptiveSurfaceProtoNet()
    features = torch.rand(3, 64)
    proto, member, available = model.construct_prototypes(features, logits([0, 1, 0]), torch.tensor([0, 1, 3]), torch.tensor([False, True, False]))
    surface, local, matching = model.classify_surface(features, proto, available)
    assert member.tolist() == [False, True, False]
    assert available.tolist() == [False, False, True]
    assert torch.equal(surface[~available], local[~available])
    assert torch.equal(matching[~available], torch.zeros(2))
    torch.testing.assert_close(surface[:, 1] - surface[:, 0], local[:, 1] - local[:, 0] + matching)


def test_independent_content_and_finite_gradients():
    model = AdaptiveSurfaceProtoNet()
    embeddings = torch.rand(4, 128, requires_grad=True)
    content = model.classify_content(embeddings)
    changed = embeddings.detach().clone()
    changed[1:] *= 2
    torch.testing.assert_close(content[0], model.classify_content(changed)[0])
    features = model.encode_surface(embeddings)
    proto, _, available = model.construct_prototypes(features, logits([1, 2, 0, 1]), torch.tensor([0, 3, 4]), torch.ones(4, dtype=torch.bool))
    surface, _, _ = model.classify_surface(features, proto, available)
    (surface.square().sum() + content.square().sum()).backward()
    assert torch.isfinite(embeddings.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for name, p in model.named_parameters() if not name.startswith('encoder.'))


def test_reference_gradient_reaches_other_selected_embedding():
    model = AdaptiveSurfaceProtoNet()
    features = torch.rand(3, 64, requires_grad=True)
    proto, _, _ = model.construct_prototypes(features, logits([1, 2, 0]), torch.tensor([0, 3]), torch.ones(3, dtype=torch.bool))
    proto[0].sum().backward()
    assert features.grad[1].abs().sum() > 0
    assert features.grad[0].abs().sum() == 0
    assert torch.isfinite(features.grad).all()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_zero_and_near_zero_surface_features_are_finite(dtype):
    model = AdaptiveSurfaceProtoNet().to(dtype=dtype)
    features = torch.zeros(4, 64, dtype=dtype)
    features[1, 0] = 1e-7
    features[2, 1] = 1e-5
    features.requires_grad_()
    prototypes, membership, available = model.construct_prototypes(
        features, logits([1, 2, 3, 0]).to(dtype), torch.tensor([0, 4]),
        torch.ones(4, dtype=torch.bool),
    )
    surface, local, matching = model.classify_surface(features, prototypes, available)
    assert membership.tolist() == [True, True, True, False]
    assert available.all()
    for result in (prototypes, surface, local, matching):
        assert result.dtype == dtype
        assert result.device == features.device
        assert torch.isfinite(result).all()
    (surface.float().sum() + prototypes.float().sum()).backward()
    assert torch.isfinite(features.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in list(model.surface_head.parameters()) + list(model.relation.parameters()))


def test_surface_normalization_preserves_ordinary_float32_behavior():
    from cell_recognition.models.adaptive_surface_proto import _normalize_surface

    features = torch.rand(5, 64, requires_grad=True)
    expected = F.normalize(features, dim=1)
    actual = _normalize_surface(features)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected_grad, = torch.autograd.grad(expected.sum(), features, retain_graph=True)
    actual_grad, = torch.autograd.grad(actual.sum(), features)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
