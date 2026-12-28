"""Dataset-independent inference for one board.

Timing values are wall-clock seconds and include device completion on
CUDA/MPS. Selected-cell comparison completes at the change-mask read.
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
from .dataset.schema import extraction_size
from .decoding import decode_visible
from .extraction import _Selection, _edges, extract_cells
from .labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES
from .models.architecture import (ADAPTIVE_SURFACE_FILM_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE,
                                  INDEPENDENT_ARCHITECTURE, ADAPTIVE_SURFACE_PROTO_ARCHITECTURE)
from .models.dual_head import DualHeadOutput
from .torch_extraction import extract_cells_torch
from .rejection import RecognitionDecision, RejectionPolicy, decide_recognition
from .encoder_batch import resolve_batch_policy
from .incremental import IncrementalWorkload, _Cache, _model_signature, _replace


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


def _describe_tensors(trace, entries):
    describe = getattr(trace, "describe_tensors", None)
    return None if describe is None else describe(entries)


def _describe_cell_outputs(trace, output, architecture):
    if output is None:
        return None
    describe = getattr(trace, "describe_tensors", None)
    if describe is None:
        return None
    if isinstance(output, torch.Tensor):
        name = "visible_logits" if architecture == INDEPENDENT_ARCHITECTURE else "logits"
        return describe(((name, output, "NC" if output.ndim == 2 else None),))
    fields = getattr(output, "_fields", None)
    if fields is not None:
        entries = []
        for field in fields:
            value = getattr(output, field)
            if isinstance(value, torch.Tensor):
                layout = ("NC" if value.ndim == 2 and field in
                          ("surface_logits", "content_logits", "local_surface_logits",
                           "pass1_surface_logits", "blank_matching_logits") else None)
                entries.append((field, value, layout))
        return _describe_tensors(trace, entries)
    if isinstance(output, (tuple, list)):
        entries = [(f"output_{index}", value, None)
                   for index, value in enumerate(output) if isinstance(value, torch.Tensor)]
        return _describe_tensors(trace, entries)
    return None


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
    if architecture == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE:
        output = DualHeadOutput(output.surface_logits, output.content_logits)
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


def _copy_predictions(predictions):
    return {name: None if value is None else value.copy() for name, value in predictions.items()}


def _compare_selected(previous, pixels, valid, requested):
    old_pixels, old_valid = previous.pixels, previous.valid
    if len(requested) < len(old_valid):
        index = torch.tensor(requested, dtype=torch.long, device=pixels.device)
        old_pixels = old_pixels.index_select(0, index)
        old_valid = old_valid.index_select(0, index)
    different = (pixels != old_pixels).flatten(1).any(dim=1)
    different |= valid != old_valid
    return np.flatnonzero(different.cpu().numpy())


def _update_evidence(previous, pixels, valid, changed, encoded):
    """Build a candidate without mutating published evidence."""
    if len(changed) < len(pixels):
        local = torch.as_tensor(changed, device=pixels.device)
        pixels = pixels.index_select(0, local)
        valid = valid.index_select(0, local)
    count = len(previous.valid)
    if len(encoded) == count:
        return pixels, None, pixels, valid
    index = torch.tensor(encoded, dtype=torch.long, device=pixels.device)
    return (pixels, index, _replace(previous.pixels, index, pixels, count),
            _replace(previous.valid, index, valid, count))


def _patch_predictions(previous, decoded, encoded):
    """Merge only local heads into a new board-aligned CPU snapshot."""
    snapshot = _copy_predictions(previous.predictions)
    indices = list(encoded)
    for name, value in decoded.items():
        if value is not None:
            snapshot[name].reshape(len(previous.valid), *value.shape[1:])[indices] = _cpu_array(value)
    return snapshot


def recognize_board(loaded: LoadedModel, image: np.ndarray, x_edges, y_edges, *, trace=None,
                    bypass_surface_context=False) -> BoardRecognitionResult:
    """Recognize all row-major slots of a native RGB image and lattice.

    The model remains on its current parameter device and is put in evaluation
    mode. Inference runs without gradients. Edges are continuous image-space
    coordinates; invalid slots retain their extracted pixels and model outputs.
    Timing excludes initial validation and synchronization, and is reported in
    seconds as described in this module's documentation. Optional
    trace(name, **metadata) returns a context manager for host spans and does
    not introduce device synchronization beyond the existing timed stages.
    For FiLM models, bypass_surface_context classifies surface features locally;
    it has no effect on other architectures.
    """
    result, _ = _recognize_board(loaded, image, x_edges, y_edges, trace=trace,
                                 bypass_surface_context=bypass_surface_context)
    return result


def _recognize_board(loaded, image, x_edges, y_edges, *, trace=None,
                     session=None, cells=None, batch_policy=None, bypass_surface_context=False):
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or not all(image.shape[:2])):
        raise ValueError("image must be a nonempty H × W × 3 uint8 RGB array")
    x = _edges(x_edges, "x_edges").copy()
    y = _edges(y_edges, "y_edges").copy()
    rows, columns = len(y) - 1, len(x) - 1
    count = rows * columns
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
    candidate = previous = workload = None
    extraction_device = torch.device('cpu') if reference else device
    contextual = loaded.spec.is_adaptive or architecture == BOARD_CONTEXT_ARCHITECTURE
    if session is not None:
        signature = _model_signature(loaded.model)
        key = None if signature is None else (
            id(loaded.model), image.shape, x.tobytes(), y.tobytes(), size, method,
            implementation, loaded.spec, str(device), signature)
        if cells is not None:
            previous = session._require_cache(key)
            selection = _Selection.from_cells(cells, rows, columns)
            options['cells'] = selection
        policy = resolve_batch_policy(device, batch_policy)

    requested_count = len(selection.indices) if previous is not None else count
    extraction_time = comparison_time = preparation_time = forward_time = decoding_time = 0.0
    with torch.inference_mode():
        if requested_count:
            loaded.model.eval()
            _synchronize(device)
            start = perf_counter()
            with trace('Extraction', device=extraction_device, inputs=requested_count):
                if reference:
                    extracted = extract_cells(image, x, y, **options)
                else:
                    with trace('Prepare native screenshot tensor', device=device):
                        native = torch.from_numpy(np.array(image, copy=True)).to(device)
                    extracted = extract_cells_torch(native, x, y, **options)
                pixels = torch.from_numpy(extracted.images) if reference else extracted.images
                pixels = pixels.reshape(requested_count, size, size, 3)
                valid = torch.from_numpy(extracted.valid) if reference else extracted.valid
                valid = valid.reshape(-1)
                _synchronize(extraction_device)
            extraction_time = perf_counter() - start

        if previous is not None:
            encoded = ()
            if requested_count:
                start = perf_counter()
                with trace('Compare selected inputs', device=extraction_device, inputs=requested_count):
                    changed = _compare_selected(previous, pixels, valid, selection.indices)
                    encoded = tuple(selection.indices[i] for i in changed)
                comparison_time = perf_counter() - start
            workload = IncrementalWorkload(count, selection.indices, encoded, batch_policy=policy.mode)
            rectangles = previous.rectangles
        else:
            rectangles = extracted.source_rectangles
            if session is not None:
                workload = IncrementalWorkload(count, tuple(range(count)), None)

        normalized = count if workload is None else workload.normalized_slots
        if normalized:
            start = perf_counter()
            with trace('Input preparation', device=device, inputs=normalized):
                index = None
                if previous is not None:
                    selected, index, pixels, valid = _update_evidence(previous, pixels, valid, changed, encoded)
                    if index is not None:
                        index = index.to(device)
                else:
                    selected = pixels
                inputs = _normalize_cells(selected.numpy() if reference else selected, device)
                model_valid = valid.to(device) if contextual else valid
                if not valid.any().item():
                    raise ValueError("Board has no extraction-valid cells")
                _synchronize(device)
            preparation_time = perf_counter() - start

            start = perf_counter()
            with trace('Forward (synchronized)', device=device):
                if session is not None:
                    output, embeddings, content, workload = session._forward(
                        inputs, index, model_valid, previous, workload, policy, trace)
                else:
                    args = (inputs,)
                    input_entries = [("images", inputs, "NCHW")]
                    bypass_film = bypass_surface_context and architecture == ADAPTIVE_SURFACE_FILM_ARCHITECTURE
                    if contextual:
                        offsets = torch.tensor([0, count], dtype=torch.int64, device=device)
                        args = (inputs, offsets, model_valid)
                        if not bypass_film:
                            input_entries.extend((("board_offsets", offsets, None),
                                                  ("extraction_valid", model_valid, None)))
                    output = None
                    with trace("Cell model forward (host call)", inputs=count, passes=1, device=device,
                               forward_subsystem="cell", forward_operation="full_board",
                               input_tensors=_describe_tensors(trace, input_entries),
                               output_tensors=lambda: _describe_cell_outputs(trace, output, architecture)):
                        if bypass_film:
                            embeddings = loaded.model.encode_cells(inputs)
                            output = DualHeadOutput(loaded.model.classify_surface_local(embeddings),
                                                    loaded.model.classify_content(embeddings))
                        else:
                            output = loaded.model(*args)
                _synchronize(device)
            forward_time = perf_counter() - start

            start = perf_counter()
            with trace('Decoding', device=device):
                decoded = _decode_predictions(output, architecture)
                _synchronize(device)
            decoding_time = perf_counter() - start
        else:
            pixels, valid = previous.pixels, previous.valid

        start = perf_counter()
        with trace('Output materialization', device=device if normalized else extraction_device):
            cell_images = _cpu_array(pixels).reshape(rows, columns, size, size, 3)
            valid_array = _cpu_array(valid).reshape(rows, columns)
            if not normalized:
                candidate = previous
                with trace('Copy cached CPU predictions', device='cpu', inputs=count):
                    predictions = _copy_predictions(previous.predictions)
            elif session is None:
                predictions = _prediction_arrays(decoded, rows, columns)
            else:
                local_only = not contextual and normalized < count
                with trace('Materialize model predictions', device=device, inputs=normalized if local_only else count):
                    if local_only:
                        snapshot = _patch_predictions(previous, decoded, encoded)
                    else:
                        snapshot = _prediction_arrays(decoded, rows, columns)
                    candidate = _Cache(key, pixels, valid, embeddings, rectangles, content, snapshot)
                    predictions = _copy_predictions(snapshot)
            source_rectangles = rectangles.copy()
        materialization_time = perf_counter() - start

    return BoardRecognitionResult(x, y, source_rectangles, cell_images, valid_array,
                                  timing=InferenceTiming(extraction_time, preparation_time, forward_time,
                                                         decoding_time, materialization_time, comparison_time),
                                  incremental_workload=workload, **predictions), candidate
