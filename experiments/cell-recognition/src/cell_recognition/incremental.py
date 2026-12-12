"""Explicit, per-board inference cache; no temporal state in trained models.

The session compares complete extracted uint8 inputs before preparing encoder
inputs and retains CPU predictions for updates that reuse every embedding.
One session is owned by one logical board; callers must not share it between
unrelated boards, or mutate the model concurrently with recognition.
"""
from dataclasses import dataclass
from numbers import Integral
from threading import Lock

import numpy as np
import torch
from torch import Tensor

from .checkpoints import LoadedModel
from .encoder_batch import EncoderBatchPolicy, encode_batch
from .models.architecture import (BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE,
                                  INDEPENDENT_ARCHITECTURE)
from .models.dual_head import DualHeadOutput


@dataclass(frozen=True)
class IncrementalWorkload:
    """Row-major slot indices; no claim of selective extraction or GPU time."""

    total_slots: int
    changed_indices: tuple[int, ...] | None
    requested_indices: tuple[int, ...]
    encoded_indices: tuple[int, ...]
    context_slots: int
    surface_classified_slots: int
    content_classified_slots: int
    visible_classified_slots: int
    cache_reset: bool
    reused_cpu_predictions: bool = False
    batch_policy: str = 'native'
    bucket_size: int | None = None

    @property
    def extracted_slots(self) -> int:
        return self.total_slots

    @property
    def normalized_slots(self) -> int:
        return self.encoded_slots

    @property
    def encoded_slots(self) -> int:
        return len(self.encoded_indices)

    @property
    def requested_encoder_inputs(self) -> int:
        """Union of dirty and explicitly requested cells, or all cells on reset."""
        return self.encoded_slots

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
    key: tuple
    pixels: Tensor
    valid: Tensor
    embeddings: Tensor
    output: Tensor | DualHeadOutput
    predictions: dict[str, np.ndarray | None] | None = None


@dataclass(frozen=True)
class _Refresh:
    key: tuple
    pixels: Tensor
    valid: Tensor
    previous: _Cache | None
    changed: tuple[int, ...] | None
    requested: tuple[int, ...]
    encoded: tuple[int, ...]
    policy: EncoderBatchPolicy

    def workload(self, *, bucket=None, context=0, surface=0, content=0, visible=0):
        return IncrementalWorkload(
            self.pixels.shape[0], self.changed, self.requested, self.encoded,
            context, surface, content, visible, self.previous is None,
            not self.encoded and self.previous is not None and self.previous.predictions is not None,
            batch_policy=self.policy.mode, bucket_size=bucket,
        )


def _indices(cells, rows, columns):
    """Validate and deduplicate explicit (row, column) refresh requests."""
    selected = set()
    for cell in cells:
        try:
            row, column = cell
        except (TypeError, ValueError) as exc:
            raise ValueError('refresh_cells must contain (row, column) pairs') from exc
        if (not isinstance(row, Integral) or isinstance(row, (bool, np.bool_))
                or not isinstance(column, Integral) or isinstance(column, (bool, np.bool_))
                or not 0 <= row < rows or not 0 <= column < columns):
            raise ValueError('refresh cell lies outside the board or is not an integer pair')
        selected.add(int(row) * columns + int(column))
    return tuple(sorted(selected))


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
    """Recognize successive images of one board using a fixed loaded model.

    Geometry, image shape, extraction contract and model mutation invalidate
    reuse. Explicit refresh cells force additional encodes, never suppress
    automatic change detection. Failed updates leave the preceding cache intact.
    Calls to recognize/reset on the same session are serialized. This API is
    intended for the registered checkpoint architectures in evaluation mode.
    Standard PyTorch in-place parameter changes invalidate cached evidence;
    callers replacing weights through untracked .data writes must reset.
    """

    def __init__(self, loaded: LoadedModel):
        self._loaded = loaded
        self._cache: _Cache | None = None
        self._lock = Lock()

    @property
    def loaded_model(self):
        return self._loaded

    def reset(self):
        with self._lock:
            self._cache = None

    def recognize(self, image, x_edges, y_edges, *, refresh_cells=(), trace=None,
                  batch_policy: EncoderBatchPolicy | None = None):
        """Recognize a complete board. Only reusable updates can use buckets.

        By default MPS uses buckets and other devices use native batches.
        Changing policy between calls preserves cached evidence.
        """
        from .inference import _recognize_board
        with self._lock:
            result, candidate = _recognize_board(
                self._loaded, image, x_edges, y_edges, trace=trace,
                incremental=self, refresh_cells=refresh_cells, batch_policy=batch_policy)
            self._cache = candidate
            return result

    def _compare(self, pixels, valid, key, requested, trace, policy):
        count = valid.numel()
        signature = _model_signature(self._loaded.model)
        key = (*key, signature)
        previous = self._cache if (signature is not None and self._cache is not None
                                   and self._cache.key == key) else None
        flat_valid = valid.reshape(-1)
        pixels = pixels.reshape(count, *pixels.shape[-3:])
        if previous is None:
            changed = None
            encoded = tuple(range(count))
        else:
            with trace('Compare extracted cell inputs', device=pixels.device, inputs=count):
                dirty = (pixels != previous.pixels).reshape(count, -1).any(dim=1)
                dirty = dirty | (flat_valid != previous.valid)
                changed = tuple(np.flatnonzero(dirty.cpu().numpy()).tolist())
            encoded = tuple(sorted(set(changed).union(requested)))
        return _Refresh(key, pixels, flat_valid, previous, changed, requested, encoded, policy)

    def _forward(self, inputs, index, valid, refresh, trace):
        model = self._loaded.model
        spec = self._loaded.spec
        device = inputs.device
        count = refresh.pixels.shape[0]
        previous = refresh.previous
        old_embeddings = previous.embeddings if previous else None
        old_output = previous.output if previous else None
        logical = len(inputs)
        bucket = refresh.policy.bucket_for(logical) if previous is not None else None
        padding = (bucket or logical) - logical
        batch = inputs
        if padding:
            with trace('Pad cell encoder inputs', device=device, inputs=padding):
                batch = torch.cat((inputs, inputs[:1].expand(padding, -1, -1, -1)))
        with trace('Cell encoder forward (host call)', inputs=len(batch), passes=1, device=device,
                   logical_inputs=logical, padded_inputs=padding, batch_policy=refresh.policy.mode,
                   bucket_size=bucket):
            selected = encode_batch(self._loaded, batch)
        if padding:
            selected = selected[:logical]
            if logical == count:
                # A full replacement retains this tensor directly. Release padded storage.
                selected = selected.clone()
        embeddings = _replace(old_embeddings, index, selected, count)

        context_slots = surface_slots = content_slots = visible_slots = 0
        architecture = spec.architecture
        if spec.is_adaptive:
            offsets = torch.tensor([0, count], dtype=torch.int64, device=device)
            with trace('Aggregate board context', device=device):
                context = model.aggregate_context(embeddings, offsets, valid.reshape(-1))
            with trace('Classify board surfaces', device=device):
                surface = model.classify_surface(embeddings, context, offsets)
            with trace('Classify local content', device=device):
                content = _replace(None if old_output is None else old_output.content_logits,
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
                output = DualHeadOutput(
                    _replace(None if old_output is None else old_output.surface_logits,
                             index, model.surface_head(selected), count),
                    _replace(None if old_output is None else old_output.content_logits,
                             index, model.content_head(selected), count))
            surface_slots = content_slots = len(inputs)
        elif architecture == INDEPENDENT_ARCHITECTURE:
            with trace('Classify local visible states', device=device):
                output = _replace(old_output, index, model.head(selected), count)
            visible_slots = len(inputs)
        else:
            raise ValueError('Unsupported incremental model architecture')
        workload = refresh.workload(bucket=bucket, context=context_slots, surface=surface_slots,
                                    content=content_slots, visible=visible_slots)
        return _Cache(refresh.key, refresh.pixels, refresh.valid, embeddings, output), workload
