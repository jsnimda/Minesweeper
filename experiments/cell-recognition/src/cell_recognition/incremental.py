"""Per-board evidence for full recognition and caller-scoped updates."""
from dataclasses import dataclass, replace
from threading import Lock

import numpy as np
import torch
from torch import Tensor

from .checkpoints import LoadedModel
from .encoder_batch import EncoderBatchPolicy, encode_batch
from .models.architecture import (BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE,
                                  INDEPENDENT_ARCHITECTURE, ADAPTIVE_SURFACE_FILM_ARCHITECTURE,
                                  ADAPTIVE_SURFACE_PROTO_ARCHITECTURE)
from .models.dual_head import DualHeadOutput


@dataclass(frozen=True)
class IncrementalWorkload:
    """Full initialization has no comparison. Targeted indices are row-major."""

    total_slots: int
    requested_indices: tuple[int, ...]
    changed_indices: tuple[int, ...] | None
    context_slots: int = 0
    surface_classified_slots: int = 0
    content_classified_slots: int = 0
    visible_classified_slots: int = 0
    batch_policy: str = 'native'
    bucket_size: int | None = None

    @property
    def targeted(self):
        return self.changed_indices is not None

    @property
    def requested_slots(self):
        return len(self.requested_indices)

    @property
    def extracted_slots(self):
        return self.requested_slots

    @property
    def compared_slots(self):
        return self.requested_slots if self.targeted else 0

    @property
    def changed_slots(self):
        return len(self.changed_indices) if self.targeted else None

    @property
    def verified_unchanged_slots(self):
        return self.compared_slots - self.changed_slots if self.targeted else 0

    @property
    def unrequested_slots(self):
        return self.total_slots - self.requested_slots

    @property
    def encoded_indices(self):
        return self.changed_indices if self.targeted else self.requested_indices

    @property
    def encoded_slots(self):
        return len(self.encoded_indices)

    @property
    def normalized_slots(self):
        return self.encoded_slots

    @property
    def reused_cpu_predictions(self):
        return not self.encoded_slots

    @property
    def physical_encoder_inputs(self) -> int:
        return self.bucket_size or self.encoded_slots

    @property
    def padded_encoder_inputs(self) -> int:
        return self.physical_encoder_inputs - self.encoded_slots

    @property
    def batch_utilization(self) -> float | None:
        return self.encoded_slots / self.physical_encoder_inputs if self.encoder_calls else None

    @property
    def reused_slots(self) -> int:
        return self.total_slots - self.encoded_slots

    @property
    def encoder_calls(self) -> int:
        return int(bool(self.encoded_indices))


@dataclass(frozen=True)
class _Cache:
    key: tuple | None
    pixels: Tensor
    valid: Tensor
    embeddings: Tensor
    rectangles: np.ndarray
    content_logits: Tensor | None
    predictions: dict[str, np.ndarray | None]


def _model_signature(model):
    # A versionless inference tensor cannot establish mutation safety. Disable
    # cache reuse for such models rather than trusting a stale embedding.
    try:
        return tuple((id(t), t._version, str(t.device), t.dtype, tuple(t.shape))
                     for t in (*model.parameters(), *model.buffers()))
    except RuntimeError:
        return None


def _replace(previous, index, updated, count):
    if previous is None or len(updated) == count:
        return updated
    result = previous.clone()
    result[index] = updated
    return result


class IncrementalBoardSession:
    """Own the complete retained evidence for one board and one loaded model.

    Call recognize_full first and again after any incompatible change. The caller
    must include every potentially affected cell in update_cells, including
    neighbors reached by fractional filters. Omitted slots keep their previous
    pixels and embeddings even on a different screenshot. Shared context can
    still change their predictions. Calls are serialized and publish only
    after successful result construction. Never mutate the model concurrently.
    Untracked weight writes through .data require explicit full recognition.
    """

    def __init__(self, loaded: LoadedModel):
        if loaded.spec.architecture == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE:
            raise NotImplementedError("ProtoNet incremental inference is not supported")
        self._loaded = loaded
        self._cache: _Cache | None = None
        self._lock = Lock()

    @property
    def loaded_model(self):
        return self._loaded

    def reset(self):
        with self._lock:
            self._cache = None

    def recognize_full(self, image, x_edges, y_edges, *, trace=None):
        """Initialize or replace the board in one recognition pass."""
        from .inference import _recognize_board
        with self._lock:
            result, self._cache = _recognize_board(
                self._loaded, image, x_edges, y_edges, trace=trace, session=self)
            return result

    def update_cells(self, image, x_edges, y_edges, cells, *, trace=None,
                     batch_policy: EncoderBatchPolicy | None = None):
        """Check only supplied (row, column) pairs. An empty iterable reads no pixels."""
        from .inference import _recognize_board
        if cells is None:
            raise ValueError('Supply cells as (row, column) pairs')
        with self._lock:
            result, self._cache = _recognize_board(
                self._loaded, image, x_edges, y_edges, trace=trace, session=self,
                cells=cells, batch_policy=batch_policy)
            return result

    def _require_cache(self, key):
        if self._cache is None or key is None or self._cache.key != key:
            raise ValueError('Full recognition required. Run recognize_full first with the current model and grid.')
        return self._cache

    def _forward(self, inputs, index, valid, previous, work, policy, trace):
        model = self._loaded.model
        spec = self._loaded.spec
        device = inputs.device
        count = work.total_slots
        old_embeddings = previous.embeddings if previous else None
        logical = len(inputs)
        bucket = policy.bucket_for(logical) if work.targeted else None
        padding = (bucket or logical) - logical
        batch = inputs
        if padding:
            with trace('Pad cell encoder inputs', device=device, inputs=padding):
                batch = torch.cat((inputs, inputs[:1].expand(padding, -1, -1, -1)))
        with trace('Cell encoder forward (host call)', inputs=len(batch), passes=1, device=device,
                   logical_inputs=logical, padded_inputs=padding, batch_policy=work.batch_policy,
                   bucket_size=bucket):
            selected = encode_batch(self._loaded, batch)
        if padding:
            selected = selected[:logical]
            if logical == count:
                # A full replacement retains this tensor directly. Release padded storage.
                selected = selected.clone()
        embeddings = _replace(old_embeddings, index, selected, count)

        content = None
        context_slots = surface_slots = content_slots = visible_slots = 0
        architecture = spec.architecture
        if architecture == ADAPTIVE_SURFACE_FILM_ARCHITECTURE:
            offsets = torch.tensor([0, count], dtype=torch.int64, device=device)
            with trace('Aggregate board context', device=device):
                context = model.aggregate_context(embeddings, offsets, valid.reshape(-1))
            with trace('Classify board surfaces', device=device):
                surface = model.classify_surface(embeddings, context, offsets)
            with trace('Classify local content', device=device):
                content = _replace(previous.content_logits if previous else None,
                                   index, model.classify_content(selected), count)
            output = DualHeadOutput(surface, content)
            context_slots = surface_slots = count
            content_slots = len(inputs)
        elif architecture == BOARD_CONTEXT_ARCHITECTURE:
            offsets = torch.tensor([0, count], dtype=torch.int64, device=device)
            with trace('Classify board context', device=device):
                output = model.classify_embeddings(embeddings, offsets, valid.reshape(-1))
            context_slots = surface_slots = content_slots = count
        elif architecture == DUAL_HEAD_ARCHITECTURE:
            with trace('Classify local surfaces and content', device=device):
                output = DualHeadOutput(model.surface_head(selected), model.content_head(selected))
            surface_slots = content_slots = logical
        elif architecture == INDEPENDENT_ARCHITECTURE:
            with trace('Classify local visible states', device=device):
                output = model.head(selected)
            visible_slots = logical
        else:
            raise ValueError('Unsupported incremental model architecture')
        work = replace(work, bucket_size=bucket, context_slots=context_slots,
                       surface_classified_slots=surface_slots, content_classified_slots=content_slots,
                       visible_classified_slots=visible_slots)
        return output, embeddings, content, work
