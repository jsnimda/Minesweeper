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


def test_digit_probability_sum_threshold_without_cap():
    model = AdaptiveSurfaceProtoNet()
    features = torch.rand(36, 64)
    probabilities = torch.full((36, 15), 0.001)
    probabilities[:, 0] = torch.linspace(0.047, 0.001, 36)
    probabilities[:, 1:9] = (1 - probabilities[:, :1] - 6 * 0.001) / 8
    _, member, available = model.construct_prototypes(features, probabilities.log(), torch.tensor([0, 36]), torch.ones(36, dtype=torch.bool))
    eligible = probabilities[:, 1:9].sum(1) >= 0.95
    assert eligible.sum() >= 32
    assert torch.equal(member, eligible)
    assert member.sum() > 32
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
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for name, p in model.named_parameters() if not name.startswith(('encoder.', 'fusion.', 'all_blank_bias')))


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


def controlled_proto(dtype=torch.float32):
    model = AdaptiveSurfaceProtoNet().to(dtype=dtype)
    with torch.no_grad():
        for p in model.relation.parameters():
            p.zero_()
        model.relation[0].weight[0, 0] = 1
        model.relation[2].weight[0, 0] = -16
        model.relation[2].bias.fill_(8)
    return model


def blank_inputs(dtype=torch.float32):
    # Digit, two revealed blanks, two unrevealed blanks, ambiguous blank,
    # invalid blank, symbol, and a blank without a digit comparison.
    features = torch.zeros(9, 64, dtype=dtype)
    features[:, 0] = 1
    features[3:5, 0] = 0
    features[3:5, 1] = 1
    content = logits([1, 0, 0, 0, 0, 0, 0, 9, 0]).to(dtype)
    matching = torch.tensor([8, 8, 8, -8, -8, 0, 8, 8, 8], dtype=dtype)
    comparison = torch.tensor([False, True, True, True, True, True, True, True, False])
    digit_member = torch.tensor([True] + [False] * 8)
    valid = torch.tensor([True, True, True, True, True, True, False, True, True])
    return features, content, matching, comparison, digit_member, torch.tensor([0, 9]), valid


def test_blank_selection_consistency_and_leave_one_out():
    model = controlled_proto()
    args = blank_inputs()
    blanks = model.construct_blank_prototypes(*args)
    assert blanks.reference_mask.tolist() == [[False, False], [False, True], [False, True],
                                               [True, False], [True, False], [False, False],
                                               [False, False], [False, False], [False, False]]
    assert blanks.prototype_available.tolist() == [[True, True]]
    assert blanks.consistency_available.tolist() == [[True, True, True]]
    assert blanks.rejected.tolist() == [[False, False]]
    torch.testing.assert_close(blanks.target_means[1, 1], args[0][2])
    torch.testing.assert_close(blanks.target_means[3, 0], args[0][4])
    assert blanks.comparison_available.all()


def test_consistency_rejects_individual_and_mutual_failures():
    model = controlled_proto()
    args = list(blank_inputs())
    # Make the revealed mean disagree with the digit, while it agrees with the
    # unrevealed mean: its individual failure and mutual failure reject both.
    args[0][1:3] = args[0][3]
    blanks = model.construct_blank_prototypes(*args)
    assert blanks.rejected.tolist() == [[True, True]]
    assert not blanks.prototype_available.any()
    assert not blanks.comparison_available.any()
    # With no unrevealed group, only the revealed prototype is rejected.
    args[3][3:5] = False
    blanks = model.construct_blank_prototypes(*args)
    assert blanks.rejected.tolist() == [[False, True]]
    assert blanks.consistency_available.tolist() == [[False, True, False]]


def test_uncapped_blank_and_singleton_exact_fallback():
    model = controlled_proto()
    n = 36
    features = torch.zeros(n, 64)
    features[:, 0] = 1
    content = logits([1] + [0] * (n - 1))
    matching = torch.linspace(4, 9, n)
    comparison = torch.ones(n, dtype=torch.bool)
    digit = torch.zeros(n, dtype=torch.bool)
    digit[0] = True
    blanks = model.construct_blank_prototypes(features, content, matching, comparison, digit,
                                               torch.tensor([0, n]), torch.ones(n, dtype=torch.bool))
    assert blanks.reference_mask[:, 1].sum() == n - 1
    # Singleton cannot compare to itself; force a nonzero correction to verify
    # fallback is exact even after fusion learns.
    args = list(blank_inputs())
    args[3][2:5] = False
    blanks = model.construct_blank_prototypes(*args)
    with torch.no_grad():
        model.fusion[-1].bias.fill_(5)
    pass1 = torch.randn(9, 2)
    result, blank_logits = model.classify_pass2(args[0], pass1, pass1, args[2], args[3], blanks)
    assert not blanks.comparison_available[1].any()
    assert torch.equal(result[1], pass1[1])
    assert torch.equal(blank_logits[1], torch.zeros(2))
    assert result[0, 1] == pass1[0, 1] + 5


def test_pass2_board_isolation_and_content_independence():
    model = controlled_proto()
    args = blank_inputs()
    features = torch.cat((args[0], args[0]))
    content = torch.cat((args[1], args[1]))
    valid = torch.cat((args[-1], args[-1]))
    offsets = torch.tensor([0, 9, 18])
    with torch.no_grad():
        model.fusion[-1].bias.fill_(2)
    first = model.classify_features(features, content, offsets, valid)
    changed = features.clone()
    changed[9:] = 0
    second = model.classify_features(changed, content, offsets, valid)
    torch.testing.assert_close(first.surface_logits[:9], second.surface_logits[:9])
    torch.testing.assert_close(first.content_logits, second.content_logits)
    torch.testing.assert_close(first.pass1_surface_logits[:9], second.pass1_surface_logits[:9])


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_pass2_finite_gradients_for_small_features(dtype):
    model = controlled_proto(dtype)
    args = list(blank_inputs(dtype))
    args[0] = args[0].clone().requires_grad_()
    # Use nonzero fusion weights so surface loss reaches blank comparisons.
    with torch.no_grad():
        model.fusion[0].weight.fill_(0.01)
        model.fusion[0].bias.fill_(0.1)
        model.fusion[2].weight.fill_(0.01)
    blanks = model.construct_blank_prototypes(*args)
    pass1 = torch.zeros(9, 2, dtype=dtype)
    surface, matching = model.classify_pass2(args[0], pass1, pass1, args[2], args[3], blanks)
    (surface.float().mean() + matching.float().mean() + blanks.target_means.float().mean()).backward()
    assert torch.isfinite(args[0].grad).all()
    assert args[0].grad[1:5].abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.relation.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.fusion.parameters())


def test_fusion_can_flip_pass1_prediction_and_starts_as_identity():
    model = controlled_proto()
    args = blank_inputs()
    blanks = model.construct_blank_prototypes(*args)
    pass1 = torch.tensor([[0., -1.]]).expand(9, -1).clone()
    initial, _ = model.classify_pass2(args[0], pass1, pass1, args[2], args[3], blanks)
    assert torch.equal(initial, pass1)
    with torch.no_grad():
        model.fusion[-1].bias.fill_(2)
    updated, _ = model.classify_pass2(args[0], pass1, pass1, args[2], args[3], blanks)
    assert (updated[:, 1] > updated[:, 0]).all()


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_pass2_zero_and_near_zero_features(dtype):
    model = controlled_proto(dtype)
    args = list(blank_inputs(dtype))
    args[0] = torch.zeros_like(args[0])
    args[0][1, 0] = 1e-7
    args[0][2, 1] = 1e-5
    args[0].requires_grad_()
    # Keep only revealed candidates, for which zero-valued means agree.
    args[3][3:5] = False
    blanks = model.construct_blank_prototypes(*args)
    surface, matching = model.classify_pass2(args[0], torch.zeros(9, 2, dtype=dtype),
                                             torch.zeros(9, 2, dtype=dtype), args[2], args[3], blanks)
    assert torch.isfinite(blanks.target_means).all()
    assert torch.isfinite(surface).all() and torch.isfinite(matching).all()
    (surface.float().mean() + matching.float().mean() + blanks.target_means.float().mean()).backward()
    assert torch.isfinite(args[0].grad).all()


def test_all_blank_prior_eligibility_is_board_local_and_uses_predictions():
    model = AdaptiveSurfaceProtoNet()
    # Five two-cell boards: blanks, digit, flag, uncertain, incomplete.
    content = logits([0, 0, 0, 1, 0, 9, 0, 0, 0, 0])
    content[7] = 0
    valid = torch.tensor([True] * 9 + [False])
    offsets = torch.arange(0, 11, 2)
    local = torch.tensor([[1., 3.]] * 10)
    initial, eligible = model.apply_all_blank_prior(local, content, offsets, valid)
    assert eligible.tolist() == [True, False, False, False, False]
    assert torch.equal(initial, local)
    with torch.no_grad():
        model.all_blank_bias.fill_(1.)
    changed, eligible = model.apply_all_blank_prior(local, content, offsets, valid)
    torch.testing.assert_close(changed[:2, 0], torch.full((2,), 2.))
    assert torch.equal(changed[2:], local[2:])
    # Local evidence can still favor revealed despite a positive bias.
    assert (changed[:2, 1] > changed[:2, 0]).all()
    assert torch.equal(changed[:, 1], local[:, 1])


def test_all_blank_prior_gradients_and_unchanged_pass1():
    model = AdaptiveSurfaceProtoNet()
    features = torch.rand(3, 64)
    content = logits([0, 0, 0])
    offsets = torch.tensor([0, 3])
    valid = torch.ones(3, dtype=torch.bool)
    optimizer = torch.optim.SGD(model.parameters(), lr=.5)
    output = model.classify_features(features, content, offsets, valid)
    assert output.all_blank_eligible.tolist() == [True]
    assert torch.equal(output.surface_logits, output.pass1_surface_logits)
    F.cross_entropy(output.surface_logits, torch.zeros(3, dtype=torch.long)).backward()
    assert model.all_blank_bias.grad is not None and torch.isfinite(model.all_blank_bias.grad)
    assert model.all_blank_bias.grad < 0
    optimizer.step()
    assert model.all_blank_bias > 0
    after = model.classify_features(features, content, offsets, valid)
    # Only the bias was updated for this assertion; optimizer also updates heads,
    # so compare the prior to the current pass 1 directly.
    assert torch.equal(after.local_surface_logits, after.pass1_surface_logits)
    torch.testing.assert_close(after.surface_logits[:, 0], after.pass1_surface_logits[:, 0] + model.all_blank_bias)
    torch.testing.assert_close(after.surface_logits[:, 1], after.pass1_surface_logits[:, 1])


def test_all_blank_prior_matches_board_loop_for_mixed_boards():
    torch.manual_seed(222)
    model = AdaptiveSurfaceProtoNet()
    model.all_blank_bias.data.fill_(1.25)
    offsets = torch.tensor([0, 1, 5, 7, 14, 20])
    content = torch.randn(20, 15)
    content[:7] = logits([0] * 7)
    content[14:20] = logits([0] * 6)
    valid = torch.ones(20, dtype=torch.bool)
    valid[4] = False
    enabled = torch.tensor([True, True, False, True, True])
    surface = torch.randn(20, 2)
    actual, eligible = model.apply_all_blank_prior(surface, content, offsets, valid, enabled_boards=enabled)
    probabilities = content.softmax(1)
    expected_eligible = torch.tensor([bool(valid[a:b].all() and (probabilities[a:b, 0] >= .95).all()
                                            and not (probabilities[a:b, 1:9].sum(1) >= .95).any() and enabled[i])
                                      for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:]))])
    expected = surface.clone()
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        if expected_eligible[i]:
            expected[start:end, 0] += model.all_blank_bias
    assert torch.equal(eligible, expected_eligible)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
