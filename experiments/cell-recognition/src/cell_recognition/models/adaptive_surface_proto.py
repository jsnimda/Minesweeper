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


class AdaptiveSurfaceProtoNet(nn.Module):
    """Pass 1 digit prototypes for contiguous packed boards.

    Selection is discrete; gradients flow through selected surface embeddings and
    the relation network. Invalid extractions cannot be references, but retain
    aligned predictions and may compare against other valid references.
    """

    reference_threshold = 0.95
    max_references = 32

    def __init__(self) -> None:
        super().__init__()
        self.encoder = AdaptiveCellEncoder()
        self.content_projection = nn.Sequential(nn.Linear(128, 128), nn.ReLU())
        self.content_head = nn.Linear(128, len(CONTENT_CLASSES))
        self.surface_projection = nn.Sequential(nn.Linear(128, 64), nn.ReLU())
        self.surface_head = nn.Linear(64, len(SURFACE_CLASSES))
        self.relation = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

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
                             board_offsets: Tensor, extraction_valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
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
        prototypes, memberships, availability = [], [], []
        for start, end in zip(offsets, offsets[1:]):
            scores = confidence[start:end]
            eligible = valid[start:end] & (scores >= self.reference_threshold)
            indices = eligible.nonzero(as_tuple=True)[0]
            if indices.numel() > self.max_references:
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

    def forward(self, images: Tensor, board_offsets: Tensor, extraction_valid: Tensor) -> PrototypeOutput:
        embeddings = self.encode_cells(images)
        content = self.classify_content(embeddings)
        features = self.encode_surface(embeddings)
        prototypes, membership, available = self.construct_prototypes(features, content, board_offsets, extraction_valid)
        surface, local, matching = self.classify_surface(features, prototypes, available)
        return PrototypeOutput(surface, content, local, matching, membership, available)
