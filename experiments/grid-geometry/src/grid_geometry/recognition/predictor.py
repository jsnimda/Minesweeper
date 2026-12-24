"""Shared model-backed prediction for evaluation and interactive recognition."""
from time import perf_counter
from contextlib import nullcontext

import numpy as np
import torch

from ..models.unet import phase_predictions
from .boundary_projection import boundary_projections_to_cpu, project_boundary_batch
from .occupancy_evidence import project_occupancy_batch
from .phase_evidence import CompactPrediction, phase_projections_to_cpu, project_phase_batch


DEFAULT_INFERENCE_BATCH_SIZE = 8


def _describe_tensors(trace, entries):
    describe = getattr(trace, "describe_tensors", None)
    return None if describe is None else describe(entries)


class ModelPredictor:
    """Same RGB normalization and activation as the observation evaluator.

    An optional trace(name, **metadata) context factory records host spans
    for batches and model calls without adding device synchronization.
    """

    def __init__(self, model, device, batch_size=DEFAULT_INFERENCE_BATCH_SIZE, *, trace=None):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("inference batch size must be a positive integer")
        self.trace = trace if trace is not None else lambda *args, **kwargs: nullcontext()
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.inference_ms = 0.0
        self.calls = 0  # Number of input images, not forward passes.
        self.forward_passes = 0
        self.prediction_payload_bytes = 0  # Host output size, not measured bus traffic.

    def __call__(self, canvases, known_masks):
        """Return ordered compact evidence, transferring no dense model outputs."""
        if len(known_masks) != len(canvases):
            raise ValueError("expected one known mask per canvas")
        for canvas, mask in zip(canvases, known_masks):
            if np.shape(mask) != np.shape(canvas)[:2] or np.asarray(mask).dtype != np.bool_:
                raise ValueError("expected a boolean known mask matching each canvas")
        outputs = []
        for first in range(0, len(canvases), self.batch_size):
            with self.trace("Compact predictor batch", inputs=min(self.batch_size, len(canvases) - first), device=self.device):
                start = perf_counter()
                images = np.stack(canvases[first:first + self.batch_size])
                tensor = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
                tensor = tensor.to(self.device, dtype=torch.float32).div_(255)
                logits = None
                with torch.inference_mode():
                    with self.trace("Geometry model forward (host call)", inputs=len(images), passes=1, device=self.device,
                                    forward_subsystem="geometry", forward_operation="compact",
                                    input_tensors=_describe_tensors(self.trace, (("images", tensor, "NCHW"),)),
                                    output_tensors=lambda: _describe_tensors(
                                        self.trace, (("phase_logits", logits, "NCHW"),))):
                        logits = self.model(tensor)
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError("nonfinite global model prediction")
                    fields = phase_predictions(logits)
                    masks = torch.from_numpy(np.stack(known_masks[first:first + len(images)])).to(self.device)
                    x, y = project_phase_batch(fields, masks)
                    phase = phase_projections_to_cpu(x, y)
                    self.prediction_payload_bytes += x.numel() * x.element_size() + y.numel() * y.element_size()
                    bx, by = project_boundary_batch(fields, masks)
                    boundaries = boundary_projections_to_cpu(bx, by)
                    self.prediction_payload_bytes += bx.numel() * bx.element_size() + by.numel() * by.element_size()
                    statistics = project_occupancy_batch(fields, masks).cpu().numpy()
                    self.prediction_payload_bytes += statistics.nbytes
                    outputs.extend(
                        CompactPrediction(
                            phase=projection,
                            boundaries=sides,
                            occupancy_statistics=means,
                        )
                        for projection, sides, means in zip(phase, boundaries, statistics)
                    )
                self.inference_ms += (perf_counter() - start) * 1000
                self.calls += len(images)
                self.forward_passes += 1
        return outputs
