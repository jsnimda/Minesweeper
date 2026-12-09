"""Conservative consensus of tile-local lattices in continuous image coordinates.

This module does not infer physical board terminations from tile edges.
The agreement tolerances are provisional and have not been calibrated.
"""
from dataclasses import dataclass
import numpy as np

from .decoder import _fields, decode_phase
from .lattice_consensus import LatticeConsensus, _consensus_coordinates, periodic_distance
from .tile_layout import adaptive_tile_starts, tile_starts
from .validation import validate_phase
from ..preprocessing import ImageTransform
from ..representation import CHANNEL_COUNT


@dataclass(frozen=True)
class TileObservation:
    box: tuple[int, int, int, int]
    hypothesis: object
    local_valid: bool
    reasons: tuple[str, ...] = ()
    fields: np.ndarray | None = None
    # Optional execution artifacts. input_array is the actual CPU-side CHW
    # model input; its representation is determined by the prediction callback.
    # full_fields includes padding and fields is its valid view. input_transform
    # maps the observation source rectangle to the model canvas.
    input_array: np.ndarray | None = None
    input_transform: ImageTransform | None = None
    full_fields: np.ndarray | None = None
    decoding: object | None = None
    local_validation: object | None = None
    input_representation: str | None = None
    resize_method: str | None = None
    # In box coordinates; None means the entire box is observed, as before.
    known_mask: np.ndarray | None = None

    def __post_init__(self):
        if self.fields is not None:
            x0, y0, x1, y1 = self.box
            if np.shape(self.fields) != (CHANNEL_COUNT, y1 - y0, x1 - x0):
                raise ValueError("tile fields must have nine channels and match the tile box")
        if self.full_fields is not None:
            shape = np.shape(self.full_fields)
            if len(shape) != 3 or shape[0] != CHANNEL_COUNT:
                raise ValueError("full fields must have nine channels")
        if self.known_mask is not None:
            mask = np.asarray(self.known_mask)
            x0, y0, x1, y1 = self.box
            if mask.dtype != np.bool_ or mask.shape != (y1-y0, x1-x0):
                raise ValueError('known mask must be boolean and match the tile box')
            # Existing local decoding and termination validation do not accept a
            # mask. Never let a partially unknown input cast a lattice vote.
            if self.local_valid and not mask.all():
                raise ValueError('local validity requires a fully observed tile')
            mask = mask.copy()
            mask.setflags(write=False)
            object.__setattr__(self, 'known_mask', mask)

    @property
    def known_box(self):
        """Fully known rectangle in canvas coordinates, or unavailable.

        A partial known mask cannot be described by this legacy rectangle.
        """
        if self.input_transform is None or (self.known_mask is not None and not self.known_mask.all()):
            return None
        x, y = self.input_transform.offset
        width, height = self.input_transform.resized_size
        return x, y, x + width, y + height

    @property
    def padding(self):
        """Left, top, right, bottom canvas padding, or unavailable."""
        box = self.known_box
        if box is None:
            return None
        width, height = self.input_transform.canvas_size
        return box[0], box[1], width - box[2], height - box[3]


def observe_tiles(rgb, tile, overlap, predict, *, retain_artifacts=False, input_representation=None):
    """Decode each tile independently; ``predict`` returns activated fields.

    Right/bottom padding is discarded before decoding, so it cannot supply
    evidence for a physical termination. With retain_artifacts, predict returns
    (activated fields, actual CPU input array); otherwise it returns fields as
    before. Retention is opt-in for existing experiment consumers.
    """
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2:
        raise ValueError('expected an RGB image at least two pixels in each dimension')
    height, width = image.shape[:2]
    xs, ys = tile_starts(width, tile, overlap), tile_starts(height, tile, overlap)
    observations = []
    for y in ys:
        for x in xs:
            part = image[y:min(y+tile, height), x:min(x+tile, width)]
            th, tw = part.shape[:2]
            padded = np.zeros((tile, tile, 3), dtype=image.dtype)
            padded[:th, :tw] = part
            prediction = predict(padded)
            full_fields, input_array = prediction if retain_artifacts else (prediction, None)
            full_fields = _fields(full_fields)
            if full_fields.shape[1:] != (tile, tile):
                raise ValueError("prediction must match the tile canvas")
            fields = full_fields[:, :th, :tw]
            decoded = decode_phase(fields)
            checked = validate_phase(fields, decoded.hypotheses[0], decoder_status=decoded.status) if decoded.hypotheses else None
            observations.append(TileObservation((x, y, x+tw, y+th), decoded.hypotheses[0] if decoded.hypotheses else None,
                                                bool(checked and checked.local_accepted),
                                                checked.local_reasons if checked else decoded.reasons, fields,
                                                input_array=input_array,
                                                input_transform=ImageTransform((tw, th), (tw, th), (tile, tile), (0, 0)) if retain_artifacts else None,
                                                full_fields=full_fields if retain_artifacts else None,
                                                decoding=decoded if retain_artifacts else None,
                                                local_validation=checked if retain_artifacts else None,
                                                input_representation=input_representation if retain_artifacts else None,
                                                resize_method='none' if retain_artifacts else None))
    return observations, (len(xs), len(ys))


def consensus(observations, *, pitch_tolerance=.05, phase_tolerance=.20, source_transforms=None):
    """Select the largest pairwise-compatible seed cluster, retaining conflicts.

    Phase origins are global boundary coordinates modulo pitch; they cannot be
    averaged until unwrapped against a common reference. No fields are averaged.
    Optional source_transforms contains one (offset_x, offset_y, scale_x,
    scale_y) per observation, mapping crop coordinates to source coordinates
    by division by scale followed by addition of offset. Transform the local
    pitch and origin before comparing lattices from independently sized crops.
    Without transforms, retain the original shared-raster coordinate system.
    """
    if source_transforms is not None:
        transforms = np.asarray(source_transforms, dtype=float)
        if (transforms.shape != (len(observations), 4)
                or not np.isfinite(transforms).all() or np.any(transforms[:, 2:] <= 0)):
            raise ValueError("invalid source transforms")
    else:
        transforms = None
    valid = [(i, o) for i, o in enumerate(observations) if o.local_valid]
    if not valid:
        return None
    def axes(index, o):
        h = o.hypothesis
        result = []
        for axis, extent in enumerate((h.x, h.y)):
            start, end = o.box[axis], o.box[axis + 2]
            origin = extent.origin + start
            pitch = extent.pitch
            if transforms is not None:
                offset, scale = transforms[index, axis], transforms[index, axis + 2]
                start, end = start / scale + offset, end / scale + offset
                origin, pitch = origin / scale + offset, pitch / scale
            anchor = origin + round(((start + end) / 2 - origin) / pitch) * pitch
            result.append((pitch, anchor))
        return result
    coordinates = {i: axes(i, o) for i, o in valid}

    def confidence(index, axis):
        hypothesis = observations[index].hypothesis
        evidence = hypothesis.x_evidence if axis == 0 else hypothesis.y_evidence
        return max(.01, evidence.coherence * evidence.magnitude)

    return _consensus_coordinates(
        coordinates, confidence, len(observations),
        pitch_tolerance=pitch_tolerance, phase_tolerance=phase_tolerance,
    )
