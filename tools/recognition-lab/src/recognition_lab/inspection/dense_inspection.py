"""Explicit, snapshot-scoped diagnostic re-inference; never used by recognition."""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from ..recognition.provenance import matches_loaded_model
from ..recognition.trace import ExecutionTrace, trace_scope, traced_job

CHANNEL_NAMES = ('Cos X', 'Sin X', 'Cos Y', 'Sin Y', 'Occupancy',
                 'Left boundary', 'Right boundary', 'Top boundary', 'Bottom boundary')
OVERVIEW_MODE = 'Prediction overview'
CHANNEL_MODES = tuple(f'Prediction: {name}' for name in CHANNEL_NAMES)
PREDICTION_MODES = (OVERVIEW_MODE, *CHANNEL_MODES)
PHASE_LEGEND = 'Blue = −1, white = 0, red = +1'
PROBABILITY_LEGEND = 'Black = 0, white = 1'


def model_matches(pipeline, provenance):
    if pipeline.phase is None or not matches_loaded_model(
            provenance, pipeline.phase_id, pipeline.phase_identity):
        return False
    path = None if pipeline.phase_path is None else str(pipeline.phase_path)
    identity = pipeline.phase_identity
    fingerprint = None if identity is None else identity.sha256
    return path == provenance.checkpoint_path and fingerprint == provenance.checkpoint_sha256


def unavailable_reason(selection, pipeline):
    snapshot, identity = selection.snapshot, selection.selected
    tile = None if snapshot is None else snapshot.prepared(identity)
    if tile is None:
        return 'Select a preliminary trial or observation first.'
    if identity.kind == 'observation' and not snapshot.resolve(identity).predicted:
        return 'This observation did not undergo model inference.'
    if not model_matches(pipeline, snapshot.result.geometry_provenance):
        return 'The original geometry model load is unavailable; rerun geometry.'
    return None


@dataclass(frozen=True, eq=False)
class DenseRequest:
    identity: object
    revision: int
    tile: object
    provenance: object

    @classmethod
    def capture(cls, selection, pipeline):
        reason = unavailable_reason(selection, pipeline)
        if reason:
            raise ValueError(reason)
        snapshot = selection.snapshot
        return cls(selection.selected, selection.dense_revision,
                   snapshot.prepared(selection.selected), snapshot.result.geometry_provenance)

    def is_current(self, selection, pipeline):
        snapshot = selection.snapshot
        return (snapshot is not None and selection.selected == self.identity
                and selection.dense_revision == self.revision
                and snapshot.prepared(self.identity) is self.tile
                and snapshot.result.geometry_provenance is self.provenance
                and model_matches(pipeline, self.provenance))


@dataclass(frozen=True, eq=False)
class DensePrediction:
    request: DenseRequest
    fields: np.ndarray
    duration_ms: float
    execution_trace: ExecutionTrace | None = None

    @property
    def payload_bytes(self):
        return self.fields.nbytes


@traced_job("Dense diagnostic re-inference", lambda value, trace: replace(value, execution_trace=trace))
def predict_dense(pipeline, request):
    """One RGB input, original resolved device, same activation as compact inference."""
    import torch
    from grid_geometry.models.unet import phase_predictions

    if not model_matches(pipeline, request.provenance):
        raise ValueError('The original geometry model load is unavailable.')
    started = perf_counter()
    device = request.provenance.resolved_device
    model = pipeline.phase.to(device).eval()
    canvas = np.asarray(request.tile.image)
    tensor = torch.from_numpy(np.stack((canvas,))).permute(0, 3, 1, 2).contiguous()
    tensor = tensor.to(device, dtype=torch.float32).div_(255)
    input_tensors = trace_scope.describe_tensors((("images", tensor, "NCHW"),))
    logits = None
    with torch.inference_mode():
        def output_tensors():
            if logits is None:
                return None
            return trace_scope.describe_tensors((("phase_logits", logits, "NCHW"),))
        with trace_scope("Dense diagnostic model forward (host call)", inputs=1, passes=1, device=device,
                         forward_subsystem="geometry", forward_operation="dense_diagnostic",
                         input_tensors=input_tensors, output_tensors=output_tensors):
            logits = model(tensor)
        expected = (1, len(CHANNEL_NAMES), *canvas.shape[:2])
        if tuple(logits.shape) != expected:
            raise ValueError(f'Expected dense logits of shape {expected}, got {tuple(logits.shape)}')
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite diagnostic model prediction')
        with trace_scope('Dense activation and host output', device=device):
            fields = phase_predictions(logits)[0].to(dtype=torch.float32, device='cpu').numpy()
    fields.setflags(write=False)
    if not model_matches(pipeline, request.provenance):
        raise ValueError('Geometry model changed during diagnostic inference.')
    return DensePrediction(request, fields, (perf_counter() - started) * 1000)


def channel_image(fields, channel, *, background=None, opacity=100):
    """Fixed scale across observations; preserve all values, including unknown pixels."""
    if not 0 <= channel < len(CHANNEL_NAMES):
        raise ValueError('Unknown prediction channel')
    if background is not None and opacity == 0:
        return background
    values = fields[channel]
    if channel < 4:
        values = np.clip(values, -1, 1)
        # Negative blue, zero white, positive red.
        low = np.clip(values + 1, 0, 1)
        high = np.clip(1 - values, 0, 1)
        rgb = np.stack((low, 1 - np.abs(values), high), axis=-1)
    else:
        values = np.clip(values, 0, 1)
        rgb = np.stack((values, values, values), axis=-1)
    prediction = Image.fromarray(np.rint(rgb * 255).astype(np.uint8))
    if background is None or opacity == 100:
        return prediction
    return Image.blend(background, prediction, opacity / 100)


def overview_size(width, height):
    return 3 * (width + 4) + 4, 3 * (height + 24) + 4


def prediction_overview(fields, *, background=None, opacity=100):
    """Native-resolution panels with separate label pixels."""
    height, width = fields.shape[1:]
    gap, label_height = 4, 20
    sheet = Image.new('RGB', overview_size(width, height), (24, 28, 32))
    draw = ImageDraw.Draw(sheet)
    for index in range(len(CHANNEL_NAMES)):
        x = gap + index % 3 * (width + gap)
        y = gap + index // 3 * (height + label_height + gap)
        draw.text((x + 2, y + 3), CHANNEL_NAMES[index], fill='white')
        sheet.paste(channel_image(fields, index, background=background, opacity=opacity), (x, y + label_height))
    return sheet
