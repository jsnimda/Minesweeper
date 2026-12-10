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

import numpy as np
import torch

from .checkpoints import LoadedModel, REFERENCE_EXTRACTOR, TORCH_EXTRACTOR
from .data.board import rgb_cells_to_tensor
from .decoding import decode_visible
from .extraction import _edges, extract_cells
from .labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES
from .models.architecture import (BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE,
                                  INDEPENDENT_ARCHITECTURE)
from .torch_extraction import extract_cells_torch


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


def recognize_board(loaded: LoadedModel, image: np.ndarray, x_edges, y_edges) -> BoardRecognitionResult:
    """Recognize all row-major slots of a native RGB image and lattice.

    The model remains on its current parameter device and is put in evaluation
    mode. Inference runs without gradients. Edges are continuous image-space
    coordinates; invalid slots retain their extracted pixels and model outputs.
    Timing excludes initial validation and synchronization, and is reported in
    seconds as described in this module's documentation.
    """
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or not all(image.shape[:2])):
        raise ValueError("image must be a nonempty H × W × 3 uint8 RGB array")
    x = _edges(x_edges, "x_edges").copy()
    y = _edges(y_edges, "y_edges").copy()
    rows, columns = len(y) - 1, len(x) - 1
    try:
        device = next(loaded.model.parameters()).device
    except StopIteration as exc:
        raise ValueError("model must have parameters to determine its device") from exc
    implementation = loaded.metadata.get("extraction_implementation", REFERENCE_EXTRACTOR)
    if implementation not in (REFERENCE_EXTRACTOR, TORCH_EXTRACTOR):
        raise ValueError("Unknown checkpoint extraction implementation")
    architecture = loaded.spec.architecture
    if architecture not in (INDEPENDENT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE):
        raise ValueError("Unknown model architecture")

    loaded.model.eval()
    _synchronize(device)
    start = perf_counter()
    with torch.inference_mode():
        if implementation == REFERENCE_EXTRACTOR:
            extracted = extract_cells(image, x, y)
        else:
            native = torch.from_numpy(np.array(image, copy=True)).to(device)
            extracted = extract_cells_torch(native, x, y)
        _synchronize(device)
        extraction_time = perf_counter() - start

        start = perf_counter()
        if implementation == REFERENCE_EXTRACTOR:
            valid = torch.from_numpy(extracted.valid).to(device)
            inputs = rgb_cells_to_tensor(extracted.images.reshape(-1, 32, 32, 3)).to(device)
        else:
            valid = extracted.valid
            inputs = (extracted.images.reshape(-1, 32, 32, 3).permute(0, 3, 1, 2)
                      .to(dtype=torch.float32, memory_format=torch.contiguous_format).div_(255))
        if not valid.any().item():
            raise ValueError("Board has no extraction-valid cells")
        _synchronize(device)
        preparation_time = perf_counter() - start

        start = perf_counter()
        if architecture == BOARD_CONTEXT_ARCHITECTURE:
            offsets = torch.tensor([0, rows * columns], dtype=torch.int64, device=device)
            output = loaded.model(inputs, offsets, valid.reshape(-1))
        else:
            output = loaded.model(inputs)
        _synchronize(device)
        forward_time = perf_counter() - start

        start = perf_counter()
        if architecture == INDEPENDENT_ARCHITECTURE:
            if not torch.isfinite(output).all().item():
                raise ValueError("Model outputs must be finite")
            probabilities = torch.softmax(output, dim=-1)
            predictions = probabilities.argmax(dim=-1)
            surface = content = invalid = None
        else:
            decoded = decode_visible(output)
            probabilities = decoded.conditional_visible_probabilities
            predictions = decoded.visible_predictions
            surface, content, invalid = (decoded.surface_probabilities,
                                         decoded.content_probabilities, decoded.invalid_mass)
        _synchronize(device)
        decoding_time = perf_counter() - start

        start = perf_counter()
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
        rectangles = extracted.source_rectangles.copy()
        _synchronize(device)
        materialization_time = perf_counter() - start

    return BoardRecognitionResult(x, y, rectangles, cell_images, valid_array, prediction_array,
                                  probability_array, surface_array, content_array, invalid_array,
                                  InferenceTiming(extraction_time, preparation_time, forward_time,
                                                  decoding_time, materialization_time))
