"""Shared model-backed prediction for evaluation and interactive recognition."""
from time import perf_counter

import numpy as np
import torch

from ..models.unet import phase_predictions
from .boundary_projection import boundary_projections_to_cpu, project_boundary_batch
from .occupancy_evidence import project_occupancy_batch
from .phase_evidence import CompactPrediction, phase_projections_to_cpu, project_phase_batch


DEFAULT_INFERENCE_BATCH_SIZE = 8


class ModelPredictor:
    """Same RGB normalization and activation as the observation evaluator."""

    def __init__(self, model, device, batch_size=DEFAULT_INFERENCE_BATCH_SIZE):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("inference batch size must be a positive integer")
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.inference_ms = 0.0
        self.calls = 0  # Number of input images, not forward passes.
        self.forward_passes = 0
        self.prediction_payload_bytes = 0  # Host output size, not measured bus traffic.

    def __call__(self, canvas):
        return self.predict_batch((canvas,))[0]

    def predict_batch(self, canvases):
        """Bound memory by batch size; return fields in input order."""
        return self._predict_batches(canvases)

    def predict_batch_compact(self, canvases, known_masks):
        """Transfer only compact phase/boundary vectors and movement means.

        Existing dense callers still receive all nine fields from predict_batch.
        The compact path does not retain any dense prediction maps.
        """
        return self._predict_batches(canvases, known_masks=known_masks)

    def predict_with_phase(self, canvas, known_mask):
        """Project preliminary phase on device but keep dense fields for reuse."""
        return self._predict_batches((canvas,), known_masks=(known_mask,), retain_dense=True)[0]

    def _predict_batches(self, canvases, *, known_masks=None, retain_dense=False):
        if known_masks is not None:
            if len(known_masks) != len(canvases):
                raise ValueError("expected one known mask per canvas")
            for canvas, mask in zip(canvases, known_masks):
                if np.shape(mask) != np.shape(canvas)[:2] or np.asarray(mask).dtype != np.bool_:
                    raise ValueError("expected a boolean known mask matching each canvas")
        outputs = []
        for first in range(0, len(canvases), self.batch_size):
            start = perf_counter()
            images = np.stack(canvases[first:first + self.batch_size])
            tensor = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
            tensor = tensor.to(self.device, dtype=torch.float32).div_(255)
            with torch.inference_mode():
                logits = self.model(tensor)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("nonfinite global model prediction")
                fields = phase_predictions(logits)
                if known_masks is None:
                    outputs.extend(fields.cpu().numpy())
                    self.prediction_payload_bytes += fields.numel() * fields.element_size()
                else:
                    masks = torch.from_numpy(np.stack(known_masks[first:first + len(images)])).to(self.device)
                    x, y = project_phase_batch(fields, masks)
                    phase = phase_projections_to_cpu(x, y)
                    self.prediction_payload_bytes += x.numel() * x.element_size() + y.numel() * y.element_size()
                    if retain_dense:
                        outputs.extend(zip(fields.cpu().numpy(), phase))
                        self.prediction_payload_bytes += fields.numel() * fields.element_size()
                    else:
                        bx, by = project_boundary_batch(fields, masks)
                        boundaries = boundary_projections_to_cpu(bx, by)
                        self.prediction_payload_bytes += bx.numel() * bx.element_size() + by.numel() * by.element_size()
                        statistics = project_occupancy_batch(fields, masks).cpu().numpy()
                        self.prediction_payload_bytes += statistics.nbytes
                        outputs.extend(
                            CompactPrediction(
                                phase=projection,
                                occupancy=None,
                                boundaries=sides,
                                occupancy_statistics=means,
                            )
                            for projection, sides, means in zip(phase, boundaries, statistics)
                        )
            self.inference_ms += (perf_counter() - start) * 1000
            self.calls += len(images)
            self.forward_passes += 1
        return outputs
