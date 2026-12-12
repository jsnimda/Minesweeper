"""Dataset-independent inference for one board.

Timing values are wall-clock seconds and include device completion on
CUDA/MPS. The incremental comparison completes at the dirty-mask read.
Extraction includes native image transfer for the torch extractor. Input
preparation includes selected-cell gathering and any input transfer.
Forward includes any encoder padding and trimming. Output
materialization includes host copies and any device-to-host transfers.
Skipped stages report zero. Model-internal waits stay in their own stage.
"""

from dataclasses import dataclass, replace
from time import perf_counter
from contextlib import nullcontext

import numpy as np
import torch

from .checkpoints import LoadedModel, REFERENCE_EXTRACTOR, TORCH_EXTRACTOR
from .data.board import rgb_cells_to_tensor
from .dataset.pitch import extraction_size
from .decoding import decode_visible
from .extraction import _edges, extract_cells
from .labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES
from .models.architecture import (BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE,
                                  INDEPENDENT_ARCHITECTURE)
from .torch_extraction import extract_cells_torch
from .rejection import RecognitionDecision, RejectionPolicy, decide_recognition
from .encoder_batch import resolve_batch_policy
from .incremental import IncrementalWorkload, _indices


@dataclass(frozen=True)
class InferenceTiming:
    """Elapsed wall-clock seconds for each synchronized inference stage."""

    extraction: float
    input_preparation: float
    forward: float
    decoding: float
    output_materialization: float
    change_detection: float = 0.0


@dataclass(frozen=True)
class BoardRecognitionResult:
    """Board-aligned CPU arrays; predictions in invalid slots are meaningless.

    Consumers must use ``extraction_valid`` to select observed cell evidence.
    Factorized diagnostics are absent for independent models.
    """

    x_edges: np.ndarray
    y_edges: np.ndarray
    source_rectangles: np.ndarray
    cell_images: np.ndarray
    extraction_valid: np.ndarray
    visible_predictions: np.ndarray
    visible_probabilities: np.ndarray
    surface_probabilities: np.ndarray | None
    content_probabilities: np.ndarray | None
    invalid_mass: np.ndarray | None
    timing: InferenceTiming
    surface_logits: np.ndarray | None = None
    content_logits: np.ndarray | None = None
    visible_logits: np.ndarray | None = None
    valid_mass: np.ndarray | None = None
    incremental_workload: IncrementalWorkload | None = None

    def decide(self, policy: RejectionPolicy = RejectionPolicy()) -> RecognitionDecision:
        """Apply a recognition policy to retained evidence, without another forward pass.

        Raw candidates and probabilities remain unchanged. Rejection is opt-in;
        use the returned decisions rather than visible_predictions for acceptance.
        """
        return decide_recognition(self.visible_probabilities, self.extraction_valid,
                                  surface_probabilities=self.surface_probabilities,
                                  content_probabilities=self.content_probabilities,
                                  invalid_mass=self.invalid_mass, valid_mass=self.valid_mass, policy=policy)

    @property
    def rows(self) -> int:
        return self.extraction_valid.shape[0]

    @property
    def columns(self) -> int:
        return self.extraction_valid.shape[1]

    @property
    def confidence(self) -> np.ndarray:
        return self.visible_probabilities.max(axis=-1)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _normalize_cells(cells, device):
    if isinstance(cells, np.ndarray):
        return rgb_cells_to_tensor(cells).to(device)
    return (cells.permute(0, 3, 1, 2)
            .to(dtype=torch.float32, memory_format=torch.contiguous_format).div_(255))


def _decode_predictions(output, architecture):
    if architecture == INDEPENDENT_ARCHITECTURE:
        if not torch.isfinite(output).all().item():
            raise ValueError("Model outputs must be finite")
        probabilities = torch.softmax(output, dim=-1)
        return dict(visible_predictions=probabilities.argmax(dim=-1), visible_probabilities=probabilities,
                    visible_logits=output, surface_probabilities=None, content_probabilities=None,
                    invalid_mass=None)
    surface, content = output
    decoded = decode_visible(output)
    return dict(visible_predictions=decoded.visible_predictions,
                visible_probabilities=decoded.conditional_visible_probabilities,
                surface_probabilities=decoded.surface_probabilities,
                content_probabilities=decoded.content_probabilities,
                invalid_mass=decoded.invalid_mass, valid_mass=decoded.valid_mass,
                surface_logits=surface, content_logits=content)


def _cpu_array(value):
    return value.detach().cpu().numpy().copy()


def _prediction_arrays(decoded, rows, columns):
    shapes = {
        "visible_probabilities": (len(VISIBLE_CLASSES),), "visible_logits": (len(VISIBLE_CLASSES),),
        "surface_probabilities": (len(SURFACE_CLASSES),), "surface_logits": (len(SURFACE_CLASSES),),
        "content_probabilities": (len(CONTENT_CLASSES),), "content_logits": (len(CONTENT_CLASSES),),
    }
    return {name: None if value is None else _cpu_array(value).reshape(rows, columns, *shapes.get(name, ()))
            for name, value in decoded.items()}


def _retain_predictions(candidate, predictions):
    if candidate.predictions is None:
        candidate = replace(candidate, predictions=predictions)
    # The snapshot never escapes the session, including on its first use.
    return candidate, {name: None if value is None else value.copy() for name, value in predictions.items()}


def recognize_board(loaded: LoadedModel, image: np.ndarray, x_edges, y_edges, *, trace=None) -> BoardRecognitionResult:
    """Recognize all row-major slots of a native RGB image and lattice.

    The model remains on its current parameter device and is put in evaluation
    mode. Inference runs without gradients. Edges are continuous image-space
    coordinates; invalid slots retain their extracted pixels and model outputs.
    Timing excludes initial validation and synchronization, and is reported in
    seconds as described in this module's documentation. Optional
    trace(name, **metadata) returns a context manager for host spans and does
    not introduce device synchronization beyond the existing timed stages.
    """
    result, _ = _recognize_board(loaded, image, x_edges, y_edges, trace=trace)
    return result


def _recognize_board(loaded, image, x_edges, y_edges, *, trace=None,
                     incremental=None, refresh_cells=(), batch_policy=None):
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or not all(image.shape[:2])):
        raise ValueError("image must be a nonempty H × W × 3 uint8 RGB array")
    x = _edges(x_edges, "x_edges").copy()
    y = _edges(y_edges, "y_edges").copy()
    rows, columns = len(y) - 1, len(x) - 1
    count = rows * columns
    requested = _indices(refresh_cells, rows, columns) if incremental is not None else ()
    candidate = workload = None
    try:
        device = next(loaded.model.parameters()).device
    except StopIteration as exc:
        raise ValueError("model must have parameters to determine its device") from exc
    implementation = loaded.metadata.get("extraction_implementation", REFERENCE_EXTRACTOR)
    if implementation not in (REFERENCE_EXTRACTOR, TORCH_EXTRACTOR):
        raise ValueError("Unknown checkpoint extraction implementation")
    reference = implementation == REFERENCE_EXTRACTOR
    architecture = loaded.spec.architecture
    if (not loaded.spec.is_adaptive
            and architecture not in (INDEPENDENT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE)):
        raise ValueError("Unknown model architecture")
    if loaded.spec.is_adaptive:
        size = extraction_size(float(np.diff(x).mean()), float(np.diff(y).mean()))
        method = loaded.metadata["preprocessing"]["extraction_method"]
    else:
        size, method = 32, "fractional"
    options = {"output_height": size, "output_width": size, "extraction_method": method}

    trace = trace if trace is not None else lambda *args, **kwargs: nullcontext()
    loaded.model.eval()
    _synchronize(device)
    start = perf_counter()
    with torch.inference_mode():
        with trace('Extraction', device='cpu' if reference else device, inputs=count):
            if reference:
                extracted = extract_cells(image, x, y, **options)
            else:
                native = torch.from_numpy(np.array(image, copy=True)).to(device)
                extracted = extract_cells_torch(native, x, y, **options)
            _synchronize(device)
        extraction_time = perf_counter() - start

        refresh = None
        comparison_time = 0.0
        if incremental is not None:
            start = perf_counter()
            with trace('Change detection', device='cpu' if reference else device):
                pixels = torch.from_numpy(extracted.images) if reference else extracted.images
                source_valid = torch.from_numpy(extracted.valid) if reference else extracted.valid
                key = (image.shape, x.tobytes(), y.tobytes(), size, method, implementation,
                       loaded.spec, str(device))
                policy = resolve_batch_policy(device, batch_policy)
                refresh = incremental._compare(pixels, source_valid, key, requested, trace, policy)
            comparison_time = perf_counter() - start

        preparation_time = forward_time = 0.0
        if refresh is not None and not refresh.encoded:
            # Exact cache hits retain a previously validated extraction mask.
            candidate, workload = refresh.previous, refresh.workload()
            output = candidate.output
        else:
            normalized = count if refresh is None else len(refresh.encoded)
            start = perf_counter()
            with trace('Input preparation', device=device, inputs=normalized):
                if refresh is None:
                    source_valid = torch.from_numpy(extracted.valid) if reference else extracted.valid
                valid = source_valid.to(device)
                cells = extracted.images.reshape(count, size, size, 3)
                index = None
                if normalized < count:
                    if reference:
                        host_index = torch.tensor(refresh.encoded, dtype=torch.long)
                        cells = cells[host_index.numpy()]
                        index = host_index.to(device)
                    else:
                        index = torch.tensor(refresh.encoded, dtype=torch.long, device=device)
                        cells = cells.index_select(0, index)
                inputs = _normalize_cells(cells, device)
                if not valid.any().item():
                    raise ValueError("Board has no extraction-valid cells")
                _synchronize(device)
            preparation_time = perf_counter() - start

            start = perf_counter()
            with trace('Forward (synchronized)', device=device):
                if refresh is not None:
                    candidate, workload = incremental._forward(inputs, index, valid, refresh, trace)
                    output = candidate.output
                elif architecture == BOARD_CONTEXT_ARCHITECTURE or loaded.spec.is_adaptive:
                    offsets = torch.tensor([0, count], dtype=torch.int64, device=device)
                    with trace("Cell model forward (host call)", inputs=count, passes=1, device=device):
                        output = loaded.model(inputs, offsets, valid.reshape(-1))
                else:
                    with trace("Cell model forward (host call)", inputs=count, passes=1, device=device):
                        output = loaded.model(inputs)
                _synchronize(device)
            forward_time = perf_counter() - start

        snapshot = candidate.predictions if candidate is not None else None
        decoding_time = 0.0
        if snapshot is None:
            start = perf_counter()
            with trace('Decoding', device=device):
                decoded = _decode_predictions(output, architecture)
                _synchronize(device)
            decoding_time = perf_counter() - start

        start = perf_counter()
        with trace('Output materialization', device=device):
            cell_images = extracted.images.copy() if reference else _cpu_array(extracted.images)
            valid_array = _cpu_array(valid if refresh is None else source_valid).reshape(rows, columns)
            rectangles = extracted.source_rectangles.copy()
            if candidate is None:
                predictions = _prediction_arrays(decoded, rows, columns)
            elif snapshot is None:
                with trace('Materialize model predictions', device=device, inputs=count):
                    predictions = _prediction_arrays(decoded, rows, columns)
                    candidate, predictions = _retain_predictions(candidate, predictions)
            else:
                with trace('Copy cached CPU predictions', device='cpu', inputs=count):
                    candidate, predictions = _retain_predictions(candidate, snapshot)
            _synchronize(device)
        materialization_time = perf_counter() - start

    return BoardRecognitionResult(x, y, rectangles, cell_images, valid_array,
                                  timing=InferenceTiming(extraction_time, preparation_time, forward_time,
                                                         decoding_time, materialization_time, comparison_time),
                                  incremental_workload=workload, **predictions), candidate
