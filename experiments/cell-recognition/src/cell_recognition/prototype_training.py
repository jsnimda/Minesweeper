"""Standalone, explicitly seeded training curriculum for surface prototypes.

No optimizer, checkpoint, validation or data-loader orchestration lives here.
Call with an absolute one-based epoch and a distinct reproducible seed per batch.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .models.adaptive_surface_proto import AdaptiveSurfaceProtoNet, PrototypeOutput
from .models.board_context import _validate_offsets
from .prototype_losses import DirectPrototypeLoss, PrototypeLoss, PrototypeLossWeights, direct_prototype_loss, prototype_loss


@dataclass(frozen=True)
class CurriculumConfig:
    phase1_fraction: float = 0.2
    phase2_fraction: float = 0.3
    # Per-reference dropout; remaining rates are per board/group events.
    reference_dropout: float = 0.05
    group_dropout: float = 0.02
    singleton_probability: float = 0.05
    incorrect_digit_probability: float = 0.02
    blank_contamination_probability: float = 0.02

    def __post_init__(self) -> None:
        fractions = (self.phase1_fraction, self.phase2_fraction)
        rates = (self.reference_dropout, self.group_dropout, self.singleton_probability,
                 self.incorrect_digit_probability, self.blank_contamination_probability)
        if (not all(math.isfinite(x) and 0 <= x <= 1 for x in fractions + rates)
                or sum(fractions) > 1):
            raise ValueError("Curriculum fractions and perturbation probabilities must be in [0, 1]")


@dataclass(frozen=True)
class CurriculumPhase:
    phase: int
    predicted_probability: float
    phase1_end: int
    phase2_end: int


def resolve_phase(epoch: int, total_epochs: int, config: CurriculumConfig = CurriculumConfig()) -> CurriculumPhase:
    """Resolve one-based absolute epochs; 1–2 epoch runs finish in phase 3.

    For three or more epochs, nonzero configured phases receive at least one
    epoch where possible, and the final epoch always exercises phase 3.
    """
    if type(epoch) is not int or type(total_epochs) is not int or not 1 <= epoch <= total_epochs:
        raise ValueError("Expected 1 <= epoch <= total_epochs with integer epoch values")
    if total_epochs == 1:
        end1 = end2 = 0
    elif total_epochs == 2:
        end1 = int(config.phase1_fraction > 0)
        end2 = end1
    else:
        end1 = min(total_epochs - 1, max(int(config.phase1_fraction > 0), round(total_epochs * config.phase1_fraction)))
        end2 = min(total_epochs - 1, max(end1 + int(config.phase2_fraction > 0),
                                         round(total_epochs * (config.phase1_fraction + config.phase2_fraction))))
    if epoch <= end1:
        return CurriculumPhase(1, 0.0, end1, end2)
    if epoch <= end2:
        return CurriculumPhase(2, (epoch - end1) / (end2 - end1 + 1), end1, end2)
    return CurriculumPhase(3, 1.0, end1, end2)


@dataclass(frozen=True)
class PerturbationDiagnostics:
    # Per-board digit, unrevealed blank, revealed blank event flags.
    group_removed: Tensor
    singleton: Tensor
    dropped_count: Tensor
    incorrect_digit_added: Tensor
    blank_contaminated: Tensor


@dataclass(frozen=True)
class PrototypeTrainingResult:
    output: PrototypeOutput
    losses: PrototypeLoss | DirectPrototypeLoss
    phase: CurriculumPhase
    # One boolean per board: True means predicted rather than assisted membership.
    predicted_source: Tensor
    perturbations: PerturbationDiagnostics
    surface_features: Tensor


def _choose(indices: Tensor, count: int, generator: torch.Generator) -> Tensor:
    order = torch.randperm(indices.numel(), generator=generator)[:count]
    return indices[order]


def training_forward(
    model: AdaptiveSurfaceProtoNet, images: Tensor, board_offsets: Tensor,
    extraction_valid: Tensor, surface: Tensor, content: Tensor, surface_valid: Tensor,
    *, epoch: int, total_epochs: int, seed: int,
    config: CurriculumConfig = CurriculumConfig(),
    weights: PrototypeLossWeights = PrototypeLossWeights(), max_pairs_per_board: int = 128,
    metric_margin: float = 1.0, supervision_strategy: str = "sampled_pairs",
    reference_limit: int = 32, consistency_weight: float = 1.0,
) -> PrototypeTrainingResult:
    """Execute one training forward and loss with no global RNG changes.

    Phase 2 chooses assisted or predicted memberships independently per board,
    with linearly increasing predicted probability. Perturbations apply only to
    assisted boards in phases 1–2, so phase 3 is exactly the inference reference
    pathway. The caller must vary ``seed`` per batch for varied sampling.
    """
    if not model.training:
        raise ValueError("training_forward requires model.train(); use model directly for evaluation")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if supervision_strategy not in ("sampled_pairs", "direct_prototypes"):
        raise ValueError("Invalid prototype supervision strategy")
    if supervision_strategy == "direct_prototypes" and (weights.metric != 0 or max_pairs_per_board != 0 or metric_margin != 1.0):
        raise ValueError("Direct prototype supervision requires zero metric weight and max_pairs_per_board, and the default metric_margin")
    if supervision_strategy == "sampled_pairs" and (reference_limit != 32 or consistency_weight != 1.0):
        raise ValueError("Direct prototype settings require direct_prototypes supervision")
    phase = resolve_phase(epoch, total_epochs, config)
    n = images.shape[0]
    offsets = _validate_offsets(board_offsets, n)
    for name, tensor, dtype in (("extraction_valid", extraction_valid, torch.bool),
                                ("surface_valid", surface_valid, torch.bool),
                                ("surface", surface, torch.int64), ("content", content, torch.int64)):
        if tensor.shape != (n,) or tensor.dtype != dtype:
            raise ValueError(f"Expected {name} with shape (N,) and dtype {dtype}")
    embeddings = model.encode_cells(images)
    content_logits = model.classify_content(embeddings)
    features = model.encode_surface(embeddings)
    device = features.device
    generator = torch.Generator(device="cpu").manual_seed(seed)
    source = torch.rand(len(offsets) - 1, generator=generator) < phase.predicted_probability
    valid = extraction_valid.cpu() & surface_valid.cpu()
    c, s = content.cpu(), surface.cpu()
    if ((c[extraction_valid.cpu()] < 0) | (c[extraction_valid.cpu()] >= 15)).any().item():
        raise ValueError("Supervised content targets must be canonical class IDs")
    if ((s[valid] < 0) | (s[valid] >= 2)).any().item():
        raise ValueError("Supervised surface targets must be canonical class IDs")
    # The predicted path is computed without consulting labels.
    _, predicted_digit, _ = model.construct_prototypes(features, content_logits, board_offsets, extraction_valid)
    digit = predicted_digit.detach().cpu().clone()
    nb = len(offsets) - 1
    removed = torch.zeros(nb, 3, dtype=torch.bool)
    singleton = torch.zeros(nb, 3, dtype=torch.bool)
    dropped = torch.zeros(nb, 3, dtype=torch.long)
    incorrect = torch.zeros(nb, dtype=torch.bool)
    contaminated = torch.zeros(nb, 2, dtype=torch.bool)
    blank_assisted = torch.zeros(n, 2, dtype=torch.bool)

    def perturb(indices: Tensor, board: int, group: int) -> Tensor:
        if indices.numel() and torch.rand((), generator=generator).item() < config.group_dropout:
            removed[board, group] = True
            return indices[:0]
        if indices.numel():
            keep = torch.rand(indices.numel(), generator=generator) >= config.reference_dropout
            dropped[board, group] = int((~keep).sum())
            indices = indices[keep]
        if indices.numel() > 1 and torch.rand((), generator=generator).item() < config.singleton_probability:
            indices = _choose(indices, 1, generator)
            singleton[board, group] = True
        return _choose(indices, min(indices.numel(), model.max_references), generator)

    for board, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if source[board]:
            continue
        local_valid = valid[start:end]
        local_c, local_s = c[start:end], s[start:end]
        candidates = torch.arange(start, end)
        digit_mask = local_valid & (local_c >= 1) & (local_c <= 8) & (local_s == 1)
        chosen = perturb(candidates[digit_mask], board, 0)
        if not removed[board, 0] and torch.rand((), generator=generator).item() < config.incorrect_digit_probability:
            others = candidates[local_valid & ~digit_mask]
            if others.numel():
                if chosen.numel() >= model.max_references:
                    chosen = chosen[:-1]
                chosen = torch.cat((chosen, _choose(others, 1, generator)))
                incorrect[board] = True
        digit[start:end] = False
        digit[chosen] = True
        if phase.phase == 1:
            continue
        for group in range(2):
            blank = local_valid & (local_c == 0) & (local_s == group)
            chosen = perturb(candidates[blank], board, group + 1)
            if not removed[board, group + 1] and torch.rand((), generator=generator).item() < config.blank_contamination_probability:
                opposite = candidates[local_valid & (local_c == 0) & (local_s == 1 - group)]
                if opposite.numel():
                    if chosen.numel() >= model.max_references:
                        chosen = chosen[:-1]
                    chosen = torch.cat((chosen, _choose(opposite, 1, generator)))
                    contaminated[board, group] = True
            blank_assisted[chosen, group] = True

    digit = digit.to(device)
    prototypes, membership, available = model.construct_prototypes(
        features, content_logits, board_offsets, extraction_valid, reference_override=digit)
    pass1, local, matching = model.classify_surface(features, prototypes, available)
    if phase.phase == 1:
        # No blank selection, consistency checks, or fusion in phase 1.
        boards = len(offsets) - 1
        blank_mask = torch.zeros(n, 2, dtype=torch.bool, device=device)
        board_mask = torch.zeros(boards, 2, dtype=torch.bool, device=device)
        check_mask = torch.zeros(boards, 3, dtype=torch.bool, device=device)
        output = PrototypeOutput(pass1, content_logits, local, matching, membership, available, pass1,
                                 blank_mask, board_mask, blank_mask, features.new_zeros(n, 2),
                                 features.new_zeros(boards, 3), check_mask, board_mask,
                                 torch.zeros(boards, dtype=torch.bool, device=device))
    else:
        predicted_blanks = model.construct_blank_prototypes(features, content_logits, matching, available,
                                                              membership, board_offsets, extraction_valid)
        blank = predicted_blanks.reference_mask.detach().cpu().clone()
        for board, (start, end) in enumerate(zip(offsets, offsets[1:])):
            if not source[board]:
                blank[start:end] = blank_assisted[start:end]
        blanks = model.construct_blank_prototypes(features, content_logits, matching, available, membership,
                                                   board_offsets, extraction_valid,
                                                   reference_override=blank.to(device),
                                                   bypass_consistency=(~source).to(device) if phase.phase == 2 else None)
        final, blank_logits = model.classify_pass2(features, pass1, local, matching, available, blanks)
        final, eligible = model.apply_all_blank_prior(final, content_logits, board_offsets, extraction_valid,
                                                      enabled_boards=source if phase.phase == 2 else None)
        output = PrototypeOutput(final, content_logits, local, matching, membership, available, pass1,
                                 blanks.reference_mask, blanks.prototype_available, blanks.comparison_available,
                                 blank_logits, blanks.consistency_logits, blanks.consistency_available, blanks.rejected, eligible)
    common = dict(weights=weights, supervise_pass2=phase.phase != 1, seed=seed)
    if supervision_strategy == "direct_prototypes":
        losses = direct_prototype_loss(model, output, features, surface, content, surface_valid, extraction_valid,
                                       board_offsets, reference_limit=reference_limit,
                                       consistency_weight=consistency_weight, **common)
    else:
        losses = prototype_loss(model, output, features, surface, content, surface_valid, extraction_valid,
                                board_offsets, max_pairs_per_board=max_pairs_per_board,
                                metric_margin=metric_margin, **common)
    diagnostics = PerturbationDiagnostics(removed, singleton, dropped, incorrect, contaminated)
    return PrototypeTrainingResult(output, losses, phase, source, diagnostics, features)
