"""Variable-resolution surface classification using per-board digit prototypes."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..labels import CONTENT_CLASSES, SURFACE_CLASSES
from .adaptive_encoder import AdaptiveCellEncoder
from .board_context import _validate_grouping


def _normalize_surface(features: Tensor) -> Tensor:
    """Normalize in FP32 for low-precision inputs, with a bounded derivative.

    The larger low-precision floor avoids overflowing FP16 gradients when they
    are cast back to the input dtype. Preserve the usual FP32/FP64 floor.
    """
    low_precision = features.dtype in (torch.float16, torch.bfloat16)
    working = features.float() if low_precision else features
    return F.normalize(working, dim=1, eps=1e-3 if low_precision else 1e-12).to(features.dtype)


class PrototypeOutput(NamedTuple):
    surface_logits: Tensor
    content_logits: Tensor
    local_surface_logits: Tensor
    matching_logits: Tensor
    reference_mask: Tensor
    comparison_available: Tensor
    pass1_surface_logits: Tensor
    blank_reference_mask: Tensor
    blank_prototype_available: Tensor
    blank_comparison_available: Tensor
    blank_matching_logits: Tensor
    consistency_logits: Tensor
    consistency_available: Tensor
    blank_rejected: Tensor
    all_blank_eligible: Tensor


class BlankPrototypes(NamedTuple):
    # Group order: unrevealed, revealed. Consistency order: digit/unrevealed,
    # digit/revealed, unrevealed/revealed.
    target_means: Tensor
    reference_mask: Tensor
    prototype_available: Tensor
    comparison_available: Tensor
    consistency_logits: Tensor
    consistency_available: Tensor
    rejected: Tensor


class AdaptiveSurfaceProtoNet(nn.Module):
    """Digit and blank surface prototypes for contiguous packed boards.

    Selection is discrete; gradients flow through selected surface embeddings and
    the relation network. Invalid extractions cannot be references, but retain
    aligned predictions and may compare against other valid references.
    """

    reference_threshold = 0.95

    def __init__(self) -> None:
        super().__init__()
        self.encoder = AdaptiveCellEncoder()
        self.content_projection = nn.Sequential(nn.Linear(128, 128), nn.ReLU())
        self.content_head = nn.Linear(128, len(CONTENT_CLASSES))
        self.surface_projection = nn.Sequential(nn.Linear(128, 64), nn.ReLU())
        self.surface_head = nn.Linear(64, len(SURFACE_CLASSES))
        self.relation = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.fusion = nn.Sequential(nn.Linear(7, 16), nn.ReLU(), nn.Linear(16, 1))
        self.all_blank_bias = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def encode_cells(self, images: Tensor) -> Tensor:
        return self.encoder(images)

    def _validate_embeddings(self, embeddings: Tensor) -> None:
        if embeddings.ndim != 2 or embeddings.shape[1] != 128 or not embeddings.is_floating_point():
            raise ValueError("Expected floating-point cell embeddings with shape (N, 128)")

    def classify_content(self, embeddings: Tensor) -> Tensor:
        self._validate_embeddings(embeddings)
        return self.content_head(self.content_projection(embeddings))

    def encode_surface(self, embeddings: Tensor) -> Tensor:
        self._validate_embeddings(embeddings)
        return self.surface_projection(embeddings)

    def construct_prototypes(self, surface_features: Tensor, content_logits: Tensor,
                             board_offsets: Tensor, extraction_valid: Tensor, *,
                             reference_override: Tensor | None = None,
                             _board_indices: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Return per-target leave-one-out means, reference membership and availability."""
        if surface_features.ndim != 2 or surface_features.shape[1] != 64 or not surface_features.is_floating_point():
            raise ValueError("Expected floating-point surface features with shape (N, 64)")
        n = surface_features.shape[0]
        if content_logits.shape != (n, len(CONTENT_CLASSES)) or not content_logits.is_floating_point():
            raise ValueError("Expected floating-point content logits with shape (N, 15)")
        offsets = _validate_grouping(surface_features, board_offsets, extraction_valid)
        normalized = _normalize_surface(surface_features)
        valid = extraction_valid.to(surface_features.device)
        if reference_override is not None:
            if not self.training:
                raise ValueError("Reference overrides are only available in training mode")
            if reference_override.shape != (n,) or reference_override.dtype != torch.bool:
                raise ValueError("Expected boolean digit reference override with shape (N,)")
            reference_override = reference_override.to(surface_features.device)
            if (reference_override & ~valid).any().item():
                raise ValueError("Reference overrides must be extraction-valid")
        member = (self.select_digit_references(content_logits, extraction_valid).to(surface_features.device)
                  if reference_override is None else reference_override)
        board = (self._packed_board_indices(offsets, surface_features.device)
                 if _board_indices is None else _board_indices)
        totals, counts = self._reference_statistics(normalized, member[:, None], board, len(offsets) - 1)
        remaining = counts[board, 0] - member.long()
        prototypes = (totals[board, 0] - normalized * member[:, None]) / remaining.clamp_min(1)[:, None]
        return prototypes, member, remaining > 0

    def select_digit_references(self, content_logits: Tensor, extraction_valid: Tensor) -> Tensor:
        confidence = content_logits.softmax(dim=1)[:, 1:9].sum(dim=1)
        return extraction_valid.to(content_logits.device) & (confidence >= self.reference_threshold)

    def select_blank_references(self, content_logits: Tensor, digit_matching_logits: Tensor,
                                digit_available: Tensor, extraction_valid: Tensor) -> Tensor:
        none = content_logits.softmax(dim=1)[:, 0]
        probability = digit_matching_logits.sigmoid().to(none.device)
        base = extraction_valid.to(none.device) & digit_available.to(none.device) & (none >= self.reference_threshold)
        return torch.stack((base & (probability <= 1 - self.reference_threshold),
                            base & (probability >= self.reference_threshold)), dim=1)

    @staticmethod
    def _packed_board_indices(offsets: list[int], device: torch.device) -> Tensor:
        lengths = torch.tensor([end - start for start, end in zip(offsets, offsets[1:])], device=device)
        return torch.repeat_interleave(torch.arange(len(offsets) - 1, device=device), lengths, output_size=offsets[-1])

    @staticmethod
    def _reference_statistics(features: Tensor, membership: Tensor, board: Tensor,
                              board_count: int) -> tuple[Tensor, Tensor]:
        """Aggregate each Boolean reference group without cell-pair matrices."""
        groups = membership.shape[1]
        sums = features.new_zeros((board_count, groups, features.shape[1]))
        sums = sums.index_add(0, board, features[:, None, :] * membership[:, :, None])
        counts = torch.zeros((board_count, groups), dtype=torch.long, device=features.device)
        counts = counts.index_add(0, board, membership.long())
        return sums, counts

    def classify_surface(self, surface_features: Tensor, prototypes: Tensor,
                         comparison_available: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return final, local and raw matching logits (zero when unavailable)."""
        if prototypes.shape != surface_features.shape or comparison_available.shape != surface_features.shape[:1] or comparison_available.dtype != torch.bool:
            raise ValueError("Expected aligned prototypes and boolean comparison availability")
        local = self.surface_head(surface_features)
        difference = (_normalize_surface(surface_features) - prototypes).abs()
        raw = self.relation(difference).squeeze(1)
        matching = torch.where(comparison_available.to(raw.device), raw, torch.zeros_like(raw))
        surface = torch.stack((local[:, 0], local[:, 1] + matching), dim=1)
        return surface, local, matching

    def construct_blank_prototypes(self, surface_features: Tensor, content_logits: Tensor,
                                   digit_matching_logits: Tensor, digit_available: Tensor,
                                   digit_reference_mask: Tensor, board_offsets: Tensor,
                                   extraction_valid: Tensor, *,
                                   reference_override: Tensor | None = None,
                                   bypass_consistency: Tensor | None = None,
                                   _board_indices: Tensor | None = None) -> BlankPrototypes:
        """Select blank references and check full-board means before leave-one-out.

        Selection uses none-content and same/different digit thresholds.
        Membership records selected candidates even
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
        if reference_override is not None:
            if not self.training:
                raise ValueError("Reference overrides are only available in training mode")
            if reference_override.shape != (n, 2) or reference_override.dtype != torch.bool:
                raise ValueError("Expected boolean blank reference override with shape (N, 2)")
            reference_override = reference_override.to(surface_features.device)
            if (reference_override & ~extraction_valid.to(surface_features.device)[:, None]).any().item():
                raise ValueError("Reference overrides must be extraction-valid")
        digit_reference_mask = digit_reference_mask.to(surface_features.device)
        members = (self.select_blank_references(content_logits, digit_matching_logits, digit_available,
                                                extraction_valid).to(surface_features.device)
                   if reference_override is None else reference_override)
        board = (self._packed_board_indices(offsets, surface_features.device)
                 if _board_indices is None else _board_indices)
        board_count = len(offsets) - 1
        all_members = torch.cat((digit_reference_mask[:, None], members), dim=1)
        totals, counts = self._reference_statistics(normalized, all_members, board, board_count)
        full_means = totals / counts.clamp_min(1).unsqueeze(-1)
        pairs = torch.tensor(((0, 1), (0, 2), (1, 2)), device=surface_features.device)
        pair_available = (counts[:, pairs[:, 0]] > 0) & (counts[:, pairs[:, 1]] > 0)
        differences = (full_means[:, pairs[:, 0]] - full_means[:, pairs[:, 1]]).abs()
        raw_checks = self.relation(differences).squeeze(-1)
        check_logits = torch.where(pair_available, raw_checks, torch.zeros_like(raw_checks))
        check_prob = check_logits.sigmoid()
        failures = pair_available & torch.stack((check_prob[:, 0] > 1 - self.reference_threshold,
                                                  check_prob[:, 1] < self.reference_threshold,
                                                  check_prob[:, 2] > 1 - self.reference_threshold), dim=1)
        rejected = torch.stack((failures[:, 0] | failures[:, 2],
                                failures[:, 1] | failures[:, 2]), dim=1)
        usable = (counts[:, 1:] > 0) & ~rejected
        if bypass_consistency is not None:
            usable = (counts[:, 1:] > 0) & (bypass_consistency[:, None] | ~rejected)
        remaining = counts[board, 1:] - members.long()
        means = (totals[board, 1:] - normalized[:, None, :] * members[:, :, None]) / remaining.clamp_min(1).unsqueeze(-1)
        available = (remaining > 0) & usable[board]
        return BlankPrototypes(means, members, usable, available, check_logits, pair_available, rejected)

    def classify_pass2(self, surface_features: Tensor, pass1_surface_logits: Tensor,
                       local_surface_logits: Tensor, digit_matching_logits: Tensor,
                       digit_available: Tensor, blanks: BlankPrototypes) -> tuple[Tensor, Tensor]:
        """Apply a learned residual where a usable blank comparison exists."""
        difference = (_normalize_surface(surface_features).unsqueeze(1) - blanks.target_means).abs()
        raw = self.relation(difference).squeeze(-1)
        blank_logits = torch.where(blanks.comparison_available, raw, torch.zeros_like(raw))
        digit_logits = torch.where(digit_available, digit_matching_logits, torch.zeros_like(digit_matching_logits))
        local_margin = local_surface_logits[:, 1] - local_surface_logits[:, 0]
        fusion_input = torch.cat((local_margin[:, None], digit_logits[:, None], blank_logits,
                                  digit_available[:, None].to(local_margin.dtype),
                                  blanks.comparison_available.to(local_margin.dtype)), dim=1)
        correction = self.fusion(fusion_input).squeeze(1)
        use = blanks.comparison_available.any(dim=1)
        revealed = torch.where(use, pass1_surface_logits[:, 1] + correction, pass1_surface_logits[:, 1])
        return torch.stack((pass1_surface_logits[:, 0], revealed), dim=1), blank_logits

    def apply_all_blank_prior(self, surface_logits: Tensor, content_logits: Tensor,
                              board_offsets: Tensor, extraction_valid: Tensor, *,
                              enabled_boards: Tensor | None = None,
                              _board_indices: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Apply the unrevealed margin bias to completely observed predicted blank boards."""
        offsets = _validate_grouping(content_logits, board_offsets, extraction_valid)
        n = content_logits.shape[0]
        if content_logits.shape != (n, len(CONTENT_CLASSES)) or surface_logits.shape != (n, 2):
            raise ValueError("Expected aligned content and surface logits")
        if enabled_boards is not None and (enabled_boards.shape != (len(offsets) - 1,) or enabled_boards.dtype != torch.bool):
            raise ValueError("Expected boolean enabled boards mask")
        probabilities = content_logits.softmax(dim=1)
        valid = extraction_valid.to(content_logits.device)
        enabled = (torch.ones(len(offsets) - 1, dtype=torch.bool, device=content_logits.device)
                   if enabled_boards is None else enabled_boards.to(content_logits.device))
        board = (self._packed_board_indices(offsets, content_logits.device)
                 if _board_indices is None else _board_indices)
        cell_eligible = (valid & (probabilities[:, 0] >= self.reference_threshold)
                         & ~(probabilities[:, 1:9].sum(dim=1) >= self.reference_threshold))
        failures = torch.zeros(len(offsets) - 1, dtype=torch.long, device=content_logits.device)
        failures = failures.index_add(0, board, (~cell_eligible).long())
        eligible = (failures == 0) & enabled
        mask = eligible[board]
        unrevealed = torch.where(mask, surface_logits[:, 0] + self.all_blank_bias.to(surface_logits.dtype), surface_logits[:, 0])
        return torch.stack((unrevealed, surface_logits[:, 1]), dim=1), eligible

    def classify_embeddings(self, embeddings: Tensor, board_offsets: Tensor,
                            extraction_valid: Tensor) -> PrototypeOutput:
        """Run both passes on cached encoder embeddings."""
        content = self.classify_content(embeddings)
        features = self.encode_surface(embeddings)
        return self.classify_features(features, content, board_offsets, extraction_valid)

    def classify_features(self, features: Tensor, content: Tensor, board_offsets: Tensor,
                          extraction_valid: Tensor) -> PrototypeOutput:
        """Run both passes on cached surface features and content logits."""
        offsets = _validate_grouping(features, board_offsets, extraction_valid)
        board = self._packed_board_indices(offsets, features.device)
        prototypes, membership, available = self.construct_prototypes(features, content, board_offsets, extraction_valid,
                                                                         _board_indices=board)
        pass1, local, matching = self.classify_surface(features, prototypes, available)
        blanks = self.construct_blank_prototypes(features, content, matching, available, membership,
                                                  board_offsets, extraction_valid, _board_indices=board)
        surface, blank_logits = self.classify_pass2(features, pass1, local, matching, available, blanks)
        surface, eligible = self.apply_all_blank_prior(surface, content, board_offsets, extraction_valid, _board_indices=board)
        return PrototypeOutput(surface, content, local, matching, membership, available, pass1,
                               blanks.reference_mask, blanks.prototype_available,
                               blanks.comparison_available, blank_logits, blanks.consistency_logits,
                               blanks.consistency_available, blanks.rejected, eligible)

    def forward(self, images: Tensor, board_offsets: Tensor, extraction_valid: Tensor) -> PrototypeOutput:
        embeddings = self.encode_cells(images)
        return self.classify_embeddings(embeddings, board_offsets, extraction_valid)
