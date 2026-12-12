"""Dataset-independent inference for one board.

Timing values are wall-clock seconds. Each stage ends with a device
synchronization on CUDA/MPS, so its time includes completion of queued work.
Extraction includes native image transfer for the torch extractor; input
preparation includes cell transfer for the reference extractor. Output
materialization includes copies to CPU. Model-internal synchronization is
part of the stage in which it occurs.
"""

from dataclasses import dataclass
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
from .incremental import IncrementalWorkload, _indices


@dataclass(frozen=True)
class InferenceTiming:
    """Elapsed wall-clock seconds for each synchronized inference stage."""

    extraction: float
    input_preparation: float
    forward: float
    decoding: float
    output_materialization: float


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
                     incremental=None, refresh_cells=()):
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or not all(image.shape[:2])):
        raise ValueError("image must be a nonempty H × W × 3 uint8 RGB array")
    x = _edges(x_edges, "x_edges").copy()
    y = _edges(y_edges, "y_edges").copy()
    rows, columns = len(y) - 1, len(x) - 1
    requested = _indices(refresh_cells, rows, columns) if incremental is not None else ()
    candidate = workload = None
    try:
        device = next(loaded.model.parameters()).device
    except StopIteration as exc:
        raise ValueError("model must have parameters to determine its device") from exc
    implementation = loaded.metadata.get("extraction_implementation", REFERENCE_EXTRACTOR)
    if implementation not in (REFERENCE_EXTRACTOR, TORCH_EXTRACTOR):
        raise ValueError("Unknown checkpoint extraction implementation")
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
        with trace('Extraction', device=device):
            if implementation == REFERENCE_EXTRACTOR:
                extracted = extract_cells(image, x, y, **options)
            else:
                native = torch.from_numpy(np.array(image, copy=True)).to(device)
                extracted = extract_cells_torch(native, x, y, **options)
            _synchronize(device)
        extraction_time = perf_counter() - start

        start = perf_counter()
        with trace('Input preparation', device=device):
            if implementation == REFERENCE_EXTRACTOR:
                valid = torch.from_numpy(extracted.valid).to(device)
                inputs = rgb_cells_to_tensor(extracted.images.reshape(-1, size, size, 3)).to(device)
            else:
                valid = extracted.valid
                inputs = (extracted.images.reshape(-1, size, size, 3).permute(0, 3, 1, 2)
                          .to(dtype=torch.float32, memory_format=torch.contiguous_format).div_(255))
            if not valid.any().item():
                raise ValueError("Board has no extraction-valid cells")
            _synchronize(device)
        preparation_time = perf_counter() - start

        start = perf_counter()
        with trace('Forward (synchronized)', device=device):
            if incremental is not None:
                pixels = (torch.from_numpy(extracted.images) if implementation == REFERENCE_EXTRACTOR
                          else extracted.images)
                key = (image.shape, x.tobytes(), y.tobytes(), size, method, implementation,
                       loaded.spec, str(device))
                output, candidate, workload = incremental._forward(
                    inputs, pixels, valid, key, requested, trace)
            elif architecture == BOARD_CONTEXT_ARCHITECTURE or loaded.spec.is_adaptive:
                offsets = torch.tensor([0, rows * columns], dtype=torch.int64, device=device)
                with trace("Cell model forward (host call)", inputs=rows * columns, passes=1, device=device):
                    output = loaded.model(inputs, offsets, valid.reshape(-1))
            else:
                with trace("Cell model forward (host call)", inputs=rows * columns, passes=1, device=device):
                    output = loaded.model(inputs)
            _synchronize(device)
        forward_time = perf_counter() - start

        start = perf_counter()
        with trace('Decoding', device=device):
            if architecture == INDEPENDENT_ARCHITECTURE:
                if not torch.isfinite(output).all().item():
                    raise ValueError("Model outputs must be finite")
                probabilities = torch.softmax(output, dim=-1)
                predictions = probabilities.argmax(dim=-1)
                surface = content = invalid = valid_mass = None
                surface_logits = content_logits = None
                visible_logits = output
            else:
                surface_logits, content_logits = output
                visible_logits = None
                decoded = decode_visible(output)
                probabilities = decoded.conditional_visible_probabilities
                predictions = decoded.visible_predictions
                valid_mass = decoded.valid_mass
                surface, content, invalid = (decoded.surface_probabilities,
                                             decoded.content_probabilities, decoded.invalid_mass)
            _synchronize(device)
        decoding_time = perf_counter() - start

        start = perf_counter()
        with trace('Output materialization', device=device):
            def cpu_array(value):
                return value.detach().cpu().numpy().copy()

            cell_images = (extracted.images.copy() if implementation == REFERENCE_EXTRACTOR
                           else cpu_array(extracted.images))
            valid_array = cpu_array(valid).reshape(rows, columns)
            prediction_array = cpu_array(predictions).reshape(rows, columns).astype(np.int64, copy=False)
            probability_array = cpu_array(probabilities).reshape(rows, columns, len(VISIBLE_CLASSES))
            surface_array = None if surface is None else cpu_array(surface).reshape(rows, columns, len(SURFACE_CLASSES))
            content_array = None if content is None else cpu_array(content).reshape(rows, columns, len(CONTENT_CLASSES))
            invalid_array = None if invalid is None else cpu_array(invalid).reshape(rows, columns)
            def head_array(logits, classes):
                return None if logits is None else cpu_array(logits).reshape(rows, columns, len(classes))

            surface_logit_array = head_array(surface_logits, SURFACE_CLASSES)
            content_logit_array = head_array(content_logits, CONTENT_CLASSES)
            visible_logit_array = head_array(visible_logits, VISIBLE_CLASSES)
            valid_mass_array = None if valid_mass is None else cpu_array(valid_mass).reshape(rows, columns)
            rectangles = extracted.source_rectangles.copy()
            _synchronize(device)
        materialization_time = perf_counter() - start

    return BoardRecognitionResult(x, y, rectangles, cell_images, valid_array, prediction_array,
                                  probability_array, surface_array, content_array, invalid_array,
                                  InferenceTiming(extraction_time, preparation_time, forward_time,
                                                  decoding_time, materialization_time),
                                  surface_logits=surface_logit_array, content_logits=content_logit_array,
                                  visible_logits=visible_logit_array, valid_mass=valid_mass_array,
                                  incremental_workload=workload), candidate
