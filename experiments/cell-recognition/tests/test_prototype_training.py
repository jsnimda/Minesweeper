from dataclasses import replace

import pytest
import torch

from cell_recognition.models.adaptive_surface_proto import AdaptiveSurfaceProtoNet
from cell_recognition.prototype_training import CurriculumConfig, resolve_phase, training_forward


def batch():
    torch.manual_seed(7)
    images = torch.rand(12, 3, 8, 8)
    offsets = torch.tensor([0, 6, 12])
    content = torch.tensor([1, 2, 0, 0, 0, 9] * 2)
    surface = torch.tensor([1, 1, 1, 0, 0, 0] * 2)
    valid = torch.ones(12, dtype=torch.bool)
    return images, offsets, valid, surface, content, valid.clone()


def forward(model, data, epoch, total=10, seed=19, **kwargs):
    return training_forward(model, *data, epoch=epoch, total_epochs=total, seed=seed,
                            max_pairs_per_board=8, **kwargs)


def test_boundaries_and_absolute_resume_epochs():
    assert [resolve_phase(i, 10).phase for i in range(1, 11)] == [1, 1, 2, 2, 2, 3, 3, 3, 3, 3]
    assert [resolve_phase(i, 5).phase for i in range(1, 6)] == [1, 2, 3, 3, 3]
    assert resolve_phase(1, 1).phase == 3
    assert [resolve_phase(i, 2).phase for i in (1, 2)] == [1, 3]
    assert resolve_phase(3, 10) == resolve_phase(2 + 1, 10)
    assert resolve_phase(3, 10).predicted_probability < resolve_phase(5, 10).predicted_probability
    with pytest.raises(ValueError):
        resolve_phase(0, 10)


def test_phase1_skips_blank_and_pass2_and_encodes_once():
    model = AdaptiveSurfaceProtoNet()
    data = batch()
    counts = [0, 0]
    h1 = model.encoder.register_forward_hook(lambda *args: counts.__setitem__(0, counts[0] + 1))
    h2 = model.content_head.register_forward_hook(lambda *args: counts.__setitem__(1, counts[1] + 1))
    def forbidden(*args, **kwargs):
        raise AssertionError('Pass 2 executed')
    model.construct_blank_prototypes = forbidden
    model.classify_pass2 = forbidden
    result = forward(model, data, 1, config=CurriculumConfig(reference_dropout=0, group_dropout=0, singleton_probability=0, incorrect_digit_probability=0, blank_contamination_probability=0))
    h1.remove(); h2.remove()
    assert counts == [1, 1]
    assert result.losses.pass1_surface.count == 12
    assert result.losses.pass2_surface.count == 0
    assert torch.equal(result.output.surface_logits, result.output.pass1_surface_logits)
    assert result.output.reference_mask.tolist() == [True, True, False, False, False, False] * 2
    result.losses.loss.backward()
    assert model.encoder.block1[0].weight.grad is not None
    assert torch.isfinite(model.encoder.block1[0].weight.grad).all()


def test_deterministic_perturbations_and_masks():
    model = AdaptiveSurfaceProtoNet()
    data = list(batch())
    data[2][1] = False
    config = CurriculumConfig(reference_dropout=0.3, group_dropout=0, singleton_probability=1,
                              incorrect_digit_probability=1, blank_contamination_probability=1)
    a = forward(model, data, 1, seed=33, config=config)
    b = forward(model, data, 1, seed=33, config=config)
    assert torch.equal(a.output.reference_mask, b.output.reference_mask)
    assert torch.equal(a.perturbations.dropped_count, b.perturbations.dropped_count)
    assert not a.output.reference_mask[1]
    assert a.perturbations.incorrect_digit_added.all()
    assert not a.perturbations.blank_contaminated.any()
    assert not a.perturbations.group_removed[:, 1:].any()
    assert not a.perturbations.singleton[:, 1:].any()
    assert not a.perturbations.dropped_count[:, 1:].any()
    assert all(a.output.reference_mask[start:end].sum() <= 32 for start, end in ((0, 6), (6, 12)))


def test_removal_and_contamination_membership():
    model = AdaptiveSurfaceProtoNet()
    data = batch()
    removal = CurriculumConfig(reference_dropout=0, group_dropout=1, singleton_probability=0,
                               incorrect_digit_probability=1, blank_contamination_probability=1)
    result = forward(model, data, 3, seed=5, config=removal)
    # Force assisted selection for this draw via a phase 2 epoch with low probability.
    if result.predicted_source.any():
        result = forward(model, data, 3, seed=0, config=removal)
    for board, (start, end) in enumerate(((0, 6), (6, 12))):
        if not result.predicted_source[board]:
            assert not result.output.reference_mask[start:end].any()
            assert not result.output.blank_reference_mask[start:end].any()
            assert result.perturbations.group_removed[board].all()
    cfg = replace(removal, group_dropout=0, incorrect_digit_probability=0)
    for seed in range(20):
        result = forward(model, data, 3, seed=seed, config=cfg)
        if (~result.predicted_source).any():
            break
    for board, (start, end) in enumerate(((0, 6), (6, 12))):
        if not result.predicted_source[board]:
            assert result.perturbations.blank_contaminated[board].all()
            mask = result.output.blank_reference_mask[start:end]
            surface = data[3][start:end]
            assert ((mask[:, 0]) & (surface == 1)).any()
            assert ((mask[:, 1]) & (surface == 0)).any()


def test_phase3_is_predicted_path_and_inference_has_no_label_access():
    model = AdaptiveSurfaceProtoNet()
    data = batch()
    result = forward(model, data, 10)
    expected = model(data[0], data[1], data[2])
    for actual, reference in zip(result.output, expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert result.predicted_source.all()
    model.eval()
    with pytest.raises(ValueError, match='train'):
        forward(model, data, 1)
    with pytest.raises(ValueError, match='training mode'):
        model.construct_prototypes(result.surface_features, result.output.content_logits, data[1], data[2], reference_override=result.output.reference_mask)
    with torch.no_grad():
        inference = model(data[0], data[1], data[2])
    for actual, reference in zip(inference, expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_supervision_mask_and_absent_groups():
    model = AdaptiveSurfaceProtoNet()
    data = list(batch())
    data[5][0] = False
    data[4][1] = 0
    data[4][6:12] = 9
    cfg = CurriculumConfig(reference_dropout=0, group_dropout=0, singleton_probability=0,
                           incorrect_digit_probability=0, blank_contamination_probability=0)
    result = forward(model, data, 1, config=cfg)
    assert not result.output.reference_mask.any()
    assert not result.output.comparison_available.any()
    assert torch.isfinite(result.losses.loss)


def test_bounded_synthetic_optimization_all_phases():
    model = AdaptiveSurfaceProtoNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    data = batch()
    seen = []
    for epoch in (1, 2, 3):
        optimizer.zero_grad()
        result = forward(model, data, epoch, total=3, seed=100 + epoch)
        seen.append(result.phase.phase)
        assert torch.isfinite(result.losses.loss)
        result.losses.loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
    assert seen == [1, 2, 3]


def test_assisted_uncapped_and_invalid_supervision_are_respected():
    model = AdaptiveSurfaceProtoNet()
    images = torch.rand(100, 3, 8, 8)
    offsets = torch.tensor([0, 100])
    valid = torch.ones(100, dtype=torch.bool)
    valid[0] = False
    surface_valid = torch.ones(100, dtype=torch.bool)
    surface_valid[1] = False
    content = torch.tensor([1] * 40 + [0] * 60)
    surface = torch.tensor([1] * 70 + [0] * 30)
    config = CurriculumConfig(reference_dropout=0, group_dropout=0, singleton_probability=0,
                              incorrect_digit_probability=0, blank_contamination_probability=0)
    result = forward(model, (images, offsets, valid, surface, content, surface_valid), 1, config=config)
    assert result.output.reference_mask.sum() == 38
    assert not result.output.reference_mask[:2].any()


def test_phase3_output_is_independent_of_ground_truth():
    model = AdaptiveSurfaceProtoNet()
    data = list(batch())
    original = forward(model, data, 3, total=3)
    data[3] = 1 - data[3]
    data[4] = torch.zeros_like(data[4])
    data[5] = torch.zeros_like(data[5])
    changed = forward(model, data, 3, total=3)
    for a, b in zip(original.output, changed.output):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_assisted_phase2_bypasses_rejection_and_trains_fusion():
    model = AdaptiveSurfaceProtoNet()
    data = batch()
    with torch.no_grad():
        for parameter in model.relation.parameters():
            parameter.zero_()  # Probability .5 rejects both blank groups.
    config = CurriculumConfig(reference_dropout=0, group_dropout=0, singleton_probability=0,
                              incorrect_digit_probability=0, blank_contamination_probability=1)
    result = forward(model, data, 3, seed=0, config=config)
    assisted = ~result.predicted_source
    assert assisted.any()
    for board, (start, end) in enumerate(((0, 6), (6, 12))):
        if assisted[board]:
            assert result.perturbations.blank_contaminated[board].all()
            assert result.output.blank_rejected[board].all()
            assert result.output.blank_prototype_available[board].all()
            assert result.output.blank_comparison_available[start:end].all()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    before = [p.detach().clone() for p in model.fusion.parameters()]
    result.losses.pass2_surface.mean.backward()
    gradients = [p.grad for p in model.fusion.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)
    optimizer.step()
    assert any(not torch.equal(p, initial) for p, initial in zip(model.fusion.parameters(), before))


def test_bypass_is_board_scoped_and_preserves_rejection_diagnostics():
    model = AdaptiveSurfaceProtoNet()
    with torch.no_grad():
        for parameter in model.relation.parameters():
            parameter.zero_()
    features = torch.rand(8, 64)
    content = torch.zeros(8, 15)
    valid = torch.ones(8, dtype=torch.bool)
    digit = torch.tensor([True, False, False, False] * 2)
    membership = torch.tensor([[False, False], [True, False], [False, True], [False, False]] * 2)
    offsets = torch.tensor([0, 4, 8])
    args = (features, content, torch.zeros(8), valid, digit, offsets, valid)
    strict = model.construct_blank_prototypes(*args, reference_override=membership)
    bypassed = model.construct_blank_prototypes(*args, reference_override=membership,
                                                bypass_consistency=torch.tensor([True, False]))
    assert strict.rejected.all() and not strict.prototype_available.any()
    assert bypassed.rejected.all()
    assert bypassed.prototype_available.tolist() == [[True, True], [False, False]]
    torch.testing.assert_close(bypassed.consistency_logits, strict.consistency_logits)
    assert torch.equal(bypassed.consistency_available, strict.consistency_available)
    assert not bypassed.comparison_available[4:].any()
    model.eval()
    with pytest.raises(ValueError, match='training mode'):
        model.construct_blank_prototypes(*args, bypass_consistency=torch.tensor([True, False]))


def test_prior_training_phase_gating_and_inference_equivalence():
    model = AdaptiveSurfaceProtoNet()
    data = batch()
    with torch.no_grad():
        model.content_head.weight.zero_()
        model.content_head.bias.fill_(-10)
        model.content_head.bias[0] = 10
        model.all_blank_bias.fill_(2.)
    config = CurriculumConfig(reference_dropout=0, group_dropout=0, singleton_probability=0,
                              incorrect_digit_probability=0, blank_contamination_probability=0)
    phase1 = forward(model, data, 1, config=config)
    assert not phase1.output.all_blank_eligible.any()
    phase2 = forward(model, data, 3, seed=0, config=config)
    assert (~phase2.predicted_source).any()
    assert torch.equal(phase2.output.all_blank_eligible.cpu(), phase2.predicted_source)
    phase3 = forward(model, data, 10, config=config)
    assert phase3.output.all_blank_eligible.all()
    ordinary = model(data[0], data[1], data[2])
    for actual, expected in zip(phase3.output, ordinary):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert phase3.losses.pass2_surface.count > 0
    phase3.losses.loss.backward()
    assert model.all_blank_bias.grad is not None and torch.isfinite(model.all_blank_bias.grad)
    assert model.all_blank_bias.grad.abs() > 0


def test_each_phase_constructs_prototypes_once_and_mixed_board_predictions_match():
    model = AdaptiveSurfaceProtoNet()
    data = batch()
    counts = {'digit': 0, 'blank': 0}
    original_digit = model.construct_prototypes
    original_blank = model.construct_blank_prototypes
    def digit(*args, **kwargs):
        counts['digit'] += 1
        if current_phase == 3:
            assert kwargs.get('reference_override') is None
        return original_digit(*args, **kwargs)
    def blank(*args, **kwargs):
        counts['blank'] += 1
        if current_phase == 3:
            assert kwargs.get('reference_override') is None
        return original_blank(*args, **kwargs)
    model.construct_prototypes = digit
    model.construct_blank_prototypes = blank
    for current_phase in (1, 2, 3):
        counts.update(digit=0, blank=0)
        result = forward(model, data, current_phase, total=3, seed=1)
        assert counts == {'digit': 1, 'blank': int(current_phase != 1)}
        result.losses.loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        model.zero_grad(set_to_none=True)
    # Phase 2 seed yields one predicted and one assisted board.
    current_phase = 2
    result = forward(model, data, 2, total=3, seed=1)
    assert result.predicted_source.tolist() == [False, True]
    expected = model.classify_features(result.surface_features, result.output.content_logits, data[1], data[2])
    for actual, reference in zip(result.output, expected):
        if actual.shape[0] == 12:
            torch.testing.assert_close(actual[6:], reference[6:], rtol=0, atol=0)
        elif actual.shape[0] == 2:
            torch.testing.assert_close(actual[1], reference[1], rtol=0, atol=0)
