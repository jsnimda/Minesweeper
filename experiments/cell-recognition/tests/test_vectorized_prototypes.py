"""Regression oracle copied from the pre-vectorization implementation (<=32 references)."""
import torch
from torch import Tensor

from torch.nn import functional as F

from cell_recognition.models.adaptive_surface_proto import AdaptiveSurfaceProtoNet, BlankPrototypes, _normalize_surface
from cell_recognition.models.board_context import _validate_grouping
from cell_recognition.labels import CONTENT_CLASSES


class LegacyPrototypes(AdaptiveSurfaceProtoNet):
    max_references = 32
    def construct_prototypes(self, surface_features: Tensor, content_logits: Tensor,
                             board_offsets: Tensor, extraction_valid: Tensor, *,
                             reference_override: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Return per-target leave-one-out means, reference membership and availability."""
        if surface_features.ndim != 2 or surface_features.shape[1] != 64 or not surface_features.is_floating_point():
            raise ValueError("Expected floating-point surface features with shape (N, 64)")
        n = surface_features.shape[0]
        if content_logits.shape != (n, len(CONTENT_CLASSES)) or not content_logits.is_floating_point():
            raise ValueError("Expected floating-point content logits with shape (N, 15)")
        offsets = _validate_grouping(surface_features, board_offsets, extraction_valid)
        normalized = _normalize_surface(surface_features)
        confidence = content_logits.softmax(dim=1)[:, 1:9].sum(dim=1).to(surface_features.device)
        valid = extraction_valid.to(surface_features.device)
        if reference_override is not None:
            if not self.training:
                raise ValueError("Reference overrides are only available in training mode")
            if reference_override.shape != (n,) or reference_override.dtype != torch.bool:
                raise ValueError("Expected boolean digit reference override with shape (N,)")
            reference_override = reference_override.to(surface_features.device)
            if (reference_override & ~valid).any().item():
                raise ValueError("Reference overrides must be extraction-valid")
        prototypes, memberships, availability = [], [], []
        for start, end in zip(offsets, offsets[1:]):
            scores = confidence[start:end]
            eligible = (valid[start:end] & (scores >= self.reference_threshold)
                        if reference_override is None else reference_override[start:end])
            indices = eligible.nonzero(as_tuple=True)[0]
            if indices.numel() > self.max_references:
                if reference_override is not None:
                    raise ValueError("Digit reference override exceeds per-board cap")
                indices = indices[scores[indices].topk(self.max_references).indices]
            member = torch.zeros(end - start, dtype=torch.bool, device=surface_features.device)
            member[indices] = True
            count = indices.numel() - member.to(torch.long)
            available = count > 0
            board = normalized[start:end]
            total = board[indices].sum(dim=0)
            prototype = (total.unsqueeze(0) - board * member.unsqueeze(1)) / count.clamp_min(1).unsqueeze(1)
            prototypes.append(prototype)
            memberships.append(member)
            availability.append(available)
        return torch.cat(prototypes), torch.cat(memberships), torch.cat(availability)

    def construct_blank_prototypes(self, surface_features: Tensor, content_logits: Tensor,
                                   digit_matching_logits: Tensor, digit_available: Tensor,
                                   digit_reference_mask: Tensor, board_offsets: Tensor,
                                   extraction_valid: Tensor, *,
                                   reference_override: Tensor | None = None,
                                   bypass_consistency: Tensor | None = None) -> BlankPrototypes:
        """Select blank references and check full-board means before leave-one-out.

        Selection ranks the joint confidence of none content and the respective
        same/different digit match. Membership records selected candidates even
        when consistency subsequently rejects their board's prototype.
        A training-only per-board bypass retains rejection diagnostics while
        allowing rejected, nonempty groups to participate in comparisons.
        """
        offsets = _validate_grouping(surface_features, board_offsets, extraction_valid)
        if bypass_consistency is not None:
            if not self.training:
                raise ValueError("Consistency bypass is only available in training mode")
            if bypass_consistency.shape != (len(offsets) - 1,) or bypass_consistency.dtype != torch.bool:
                raise ValueError("Expected boolean consistency bypass with shape (number of boards,)")
            bypass_consistency = bypass_consistency.to(surface_features.device)
        n = surface_features.shape[0]
        if (surface_features.shape != (n, 64) or content_logits.shape != (n, 15)
                or digit_matching_logits.shape != (n,) or digit_available.shape != (n,)
                or digit_reference_mask.shape != (n,) or digit_available.dtype != torch.bool
                or digit_reference_mask.dtype != torch.bool):
            raise ValueError("Expected aligned surface features, content logits and digit comparisons")
        normalized = _normalize_surface(surface_features)
        none = content_logits.softmax(dim=1)[:, 0].to(surface_features.device)
        probability = digit_matching_logits.sigmoid().to(surface_features.device)
        valid = extraction_valid.to(surface_features.device) & digit_available.to(surface_features.device)
        if reference_override is not None:
            if not self.training:
                raise ValueError("Reference overrides are only available in training mode")
            if reference_override.shape != (n, 2) or reference_override.dtype != torch.bool:
                raise ValueError("Expected boolean blank reference override with shape (N, 2)")
            reference_override = reference_override.to(surface_features.device)
            if (reference_override & ~extraction_valid.to(surface_features.device)[:, None]).any().item():
                raise ValueError("Reference overrides must be extraction-valid")
        digit_reference_mask = digit_reference_mask.to(surface_features.device)
        means, members, usable, available, checks, checked, rejected = [], [], [], [], [], [], []
        for board_index, (start, end) in enumerate(zip(offsets, offsets[1:])):
            board = normalized[start:end]
            p = probability[start:end]
            base = valid[start:end] & (none[start:end] >= self.reference_threshold)
            eligible = (base & (p <= 1 - self.reference_threshold),
                        base & (p >= self.reference_threshold))
            if reference_override is not None:
                eligible = (reference_override[start:end, 0], reference_override[start:end, 1])
            scores = (none[start:end] * (1 - p), none[start:end] * p)
            board_members, totals, counts, full_means = [], [], [], []
            for mask, score in zip(eligible, scores):
                indices = mask.nonzero(as_tuple=True)[0]
                if indices.numel() > self.max_references:
                    if reference_override is not None:
                        raise ValueError("Blank reference override exceeds per-board cap")
                    indices = indices[score[indices].topk(self.max_references).indices]
                member = torch.zeros(end - start, dtype=torch.bool, device=board.device)
                member[indices] = True
                total = board[indices].sum(dim=0)
                count = indices.numel()
                board_members.append(member)
                totals.append(total)
                counts.append(count)
                full_means.append(total / max(count, 1))
            digit_mask = digit_reference_mask[start:end]
            digit_count = digit_mask.sum().clamp_min(1)
            digit_mean = board[digit_mask].sum(dim=0) / digit_count
            pair_available = torch.stack((digit_mask.any() & (counts[0] > 0),
                                          digit_mask.any() & (counts[1] > 0),
                                          torch.tensor(counts[0] > 0 and counts[1] > 0, device=board.device)))
            differences = torch.stack(((digit_mean - full_means[0]).abs(),
                                       (digit_mean - full_means[1]).abs(),
                                       (full_means[0] - full_means[1]).abs()))
            raw_checks = self.relation(differences).squeeze(1)
            check_logits = torch.where(pair_available, raw_checks, torch.zeros_like(raw_checks))
            check_prob = check_logits.sigmoid()
            failures = pair_available & torch.stack((check_prob[0] > 1 - self.reference_threshold,
                                                      check_prob[1] < self.reference_threshold,
                                                      check_prob[2] > 1 - self.reference_threshold))
            board_rejected = torch.stack((failures[0] | failures[2], failures[1] | failures[2]))
            board_usable = torch.tensor([count > 0 for count in counts], device=board.device) & ~board_rejected
            if bypass_consistency is not None:
                board_usable = torch.tensor([count > 0 for count in counts], device=board.device) & (bypass_consistency[board_index] | ~board_rejected)
            board_means, board_available = [], []
            for group in range(2):
                member = board_members[group]
                remaining = counts[group] - member.long()
                board_means.append((totals[group].unsqueeze(0) - board * member.unsqueeze(1))
                                   / remaining.clamp_min(1).unsqueeze(1))
                board_available.append((remaining > 0) & board_usable[group])
            means.append(torch.stack(board_means, dim=1))
            members.append(torch.stack(board_members, dim=1))
            usable.append(board_usable)
            available.append(torch.stack(board_available, dim=1))
            checks.append(check_logits)
            checked.append(pair_available)
            rejected.append(board_rejected)
        return BlankPrototypes(torch.cat(means), torch.cat(members), torch.stack(usable),
                               torch.cat(available), torch.stack(checks), torch.stack(checked),
                               torch.stack(rejected))



def test_matches_legacy_outputs_and_gradients_for_mixed_packed_boards():
    torch.manual_seed(157)
    model = AdaptiveSurfaceProtoNet().train()
    legacy = LegacyPrototypes().train()
    legacy.load_state_dict(model.state_dict())
    offsets = torch.tensor([0, 1, 7, 18, 30])
    n = int(offsets[-1])
    features = torch.randn(n, 64, requires_grad=True)
    old_features = features.detach().clone().requires_grad_()
    content = torch.full((n, 15), -8.)
    classes = torch.tensor([1, 0, 1, 2, 0, 0, 9, 0, 0, 9, 1, 1, 2, 0, 0, 0, 9, 1, 1, 1, 0, 0, 0, 0, 0, 9, 1, 1, 0, 0])
    content[torch.arange(n), classes] = 8
    valid = torch.ones(n, dtype=torch.bool)
    valid[[4, 14, 24]] = False
    # Both predicted masks and the training-only override path are checked.
    digit_override = ((classes >= 1) & (classes <= 8) & valid)
    blank_override = torch.stack((valid & (classes == 0) & (torch.arange(n) % 2 == 0),
                                  valid & (classes == 0) & (torch.arange(n) % 2 == 1)), dim=1)
    bypass = torch.tensor([False, True, False, True])
    match = torch.linspace(-7, 7, n)
    for use_override in (False, True):
        digit_kwargs = {'reference_override': digit_override} if use_override else {}
        actual = model.construct_prototypes(features, content, offsets, valid, **digit_kwargs)
        expected = legacy.construct_prototypes(old_features, content, offsets, valid, **digit_kwargs)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        blank_kwargs = {'reference_override': blank_override, 'bypass_consistency': bypass} if use_override else {}
        actual_blank = model.construct_blank_prototypes(features, content, match, actual[2], actual[1], offsets, valid, **blank_kwargs)
        old_blank = legacy.construct_blank_prototypes(old_features, content, match, expected[2], expected[1], offsets, valid, **blank_kwargs)
        for a, b in zip(actual_blank, old_blank):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        actual_loss = actual[0].square().sum() + actual_blank.target_means.square().sum() + actual_blank.consistency_logits.sum()
        expected_loss = expected[0].square().sum() + old_blank.target_means.square().sum() + old_blank.consistency_logits.sum()
        actual_grad = torch.autograd.grad(actual_loss, (features, *model.relation.parameters()), retain_graph=True)
        old_grad = torch.autograd.grad(expected_loss, (old_features, *legacy.relation.parameters()), retain_graph=True)
        for a, b in zip(actual_grad, old_grad):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
            assert torch.isfinite(a).all()


def test_uncapped_training_overrides_and_board_isolation():
    torch.manual_seed(33)
    model = AdaptiveSurfaceProtoNet().train()
    features = torch.randn(84, 64, requires_grad=True)
    content = torch.full((84, 15), -10.)
    content[:, 1] = 10
    valid = torch.ones(84, dtype=torch.bool)
    valid[41] = False
    offsets = torch.tensor([0, 42, 84])
    override = valid.clone()
    proto, member, available = model.construct_prototypes(features, content, offsets, valid, reference_override=override)
    assert member.sum().item() == 83 and available.all()
    z = F.normalize(features, dim=1)
    torch.testing.assert_close(proto[0], z[1:41].mean(0))
    torch.testing.assert_close(proto[42], (z[42:84].sum(0) - z[42]) / 41)
    changed = features.detach().clone()
    changed[42:] *= -1
    isolated, _, _ = model.construct_prototypes(changed, content, offsets, valid, reference_override=override)
    torch.testing.assert_close(proto[:42], isolated[:42])
    blank_override = torch.stack((override, override), dim=1)
    blanks = model.construct_blank_prototypes(features, content, torch.zeros(84), available, member, offsets, valid,
                                               reference_override=blank_override, bypass_consistency=torch.ones(2, dtype=torch.bool))
    assert blanks.reference_mask.sum().item() == 166
    torch.testing.assert_close(blanks.target_means[0, 0], z[1:41].mean(0))
    (proto.square().mean() + blanks.target_means.square().mean()).backward()
    assert torch.isfinite(features.grad).all()
