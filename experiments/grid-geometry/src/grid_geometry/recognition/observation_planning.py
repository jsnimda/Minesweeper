"""Prepare fixed-canvas observations without running recognition or inference.

Boxes and transforms use continuous pixel-edge coordinates. RGB resampling uses
Pillow's bilinear filter, matching the existing preprocessing path.
"""
from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np
from PIL import Image

from ..geometry import coordinate_array, validate_size
from ..representation import CHANNEL_COUNT
from ..preprocessing import DEFAULT_CANVAS_SIZE, ImageTransform
from .tile_layout import adaptive_tile_starts


@dataclass(frozen=True)
class PreparedTile:
    """A scaled-crop tile, top-left aligned on a fixed model canvas.

    ``known_mask`` covers the entire canvas, including model padding. Only
    true pixels are guaranteed to derive exclusively from screenshot pixels.
    ``box`` is in scaled-crop coordinates, excluding model padding.
    """
    box: tuple[int, int, int, int]
    image: Image.Image
    known_mask: np.ndarray
    crop_transform: ImageTransform
    requested_box: tuple[int, int, int, int]

    @property
    def tile_known_mask(self):
        x0, y0, x1, y1 = self.box
        return self.known_mask[:y1-y0, :x1-x0]

    def screen_to_input(self, coordinates):
        values = coordinate_array(coordinates, name='coordinates')
        if not values.ndim or values.shape[-1] not in (2, 4):
            raise ValueError('coordinates must end with two point or four xyxy box values')
        count = values.shape[-1] // 2
        crop = values - self.requested_box[:2] * count
        return self.crop_transform.to_canvas(crop) - self.box[:2] * count

    def input_to_screen(self, coordinates):
        values = coordinate_array(coordinates, name='coordinates')
        if not values.ndim or values.shape[-1] not in (2, 4):
            raise ValueError('coordinates must end with two point or four xyxy box values')
        count = values.shape[-1] // 2
        scaled = values + self.box[:2] * count
        return self.crop_transform.to_source(scaled) + self.requested_box[:2] * count

    def pitch_to_input(self, pitch):
        """Transform an (x, y) pitch or other coordinate displacement."""
        values = coordinate_array(pitch, name='pitch')
        if values.shape[-1:] != (2,):
            raise ValueError('pitch must end with two values')
        return values * (self.crop_transform.scale_x, self.crop_transform.scale_y)

    def pitch_to_screen(self, pitch):
        values = coordinate_array(pitch, name='pitch')
        if values.shape[-1:] != (2,):
            raise ValueError('pitch must end with two values')
        return values / (self.crop_transform.scale_x, self.crop_transform.scale_y)


@dataclass(frozen=True)
class PreparedObservations:
    requested_box: tuple[int, int, int, int]
    transform: ImageTransform
    tiles: tuple[PreparedTile, ...]
    layout: tuple[int, int]


def _known_axis(source_length, resized_length, known_start, known_end):
    """Conservative support of Pillow's antialiased bilinear resize kernel."""
    if known_start >= known_end:
        return np.zeros(resized_length, dtype=bool)
    if source_length == resized_length:
        i = np.arange(resized_length)
        return (i >= known_start) & (i < known_end)
    ratio = source_length / resized_length
    centers = (np.arange(resized_length) + .5) * ratio
    radius = max(1., ratio)
    left = np.ones(resized_length, dtype=bool) if known_start == 0 else centers - radius >= known_start
    right = np.ones(resized_length, dtype=bool) if known_end == source_length else centers + radius <= known_end
    return left & right


def prepare_observations(image, requested_box, *, scale=1., tile_size=DEFAULT_CANVAS_SIZE, overlap=0):
    """Extract an unclipped crop and prepare adaptive fixed-size model inputs.

    The source is always the supplied original screenshot. The requested box
    has integer pixel edges and can lie partly or wholly outside it. ``overlap``
    is a pixel count applied to both axes. This function does not decode fields.
    """
    if not isinstance(image, Image.Image):
        raise ValueError('image must be a PIL image')
    validate_size(image.size, name='image size')
    if (not isinstance(requested_box, (tuple, list)) or len(requested_box) != 4 or
            any(not isinstance(v, Integral) or isinstance(v, bool) for v in requested_box)):
        raise ValueError('requested box must contain four integer coordinates')
    x0, y0, x1, y1 = map(int, requested_box)
    if x1 <= x0 or y1 <= y0:
        raise ValueError('requested box must have positive dimensions')
    if not isinstance(scale, Real) or isinstance(scale, bool) or not math.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError('scale must be finite and in (0, 1]')
    tw, th = validate_size(tile_size, name='tile size')
    width, height = x1-x0, y1-y0
    resized = (max(1, round(width * scale)), max(1, round(height * scale)))
    transform = ImageTransform((width, height), resized, resized, (0, 0))
    # Pillow crop fills off-image areas with black and preserves the requested extent.
    source = (image if image.mode == "RGB" else image.convert("RGB")).crop((x0, y0, x1, y1))
    scaled = source if resized == source.size else source.resize(resized, Image.Resampling.BILINEAR)
    kx0, ky0 = max(0, -x0), max(0, -y0)
    kx1, ky1 = min(width, image.width-x0), min(height, image.height-y0)
    kx = _known_axis(width, resized[0], kx0, kx1)
    ky = _known_axis(height, resized[1], ky0, ky1)
    known = ky[:, None] & kx[None, :]
    xs = adaptive_tile_starts(resized[0], tw, overlap)
    ys = adaptive_tile_starts(resized[1], th, overlap)
    tiles = []
    for y in ys:
        for x in xs:
            right, bottom = min(x+tw, resized[0]), min(y+th, resized[1])
            canvas = Image.new('RGB', (tw, th))
            canvas.paste(scaled.crop((x, y, right, bottom)), (0, 0))
            mask = np.zeros((th, tw), dtype=bool)
            mask[:bottom-y, :right-x] = known[y:bottom, x:right]
            tiles.append(PreparedTile((x, y, right, bottom), canvas, mask, transform, (x0, y0, x1, y1)))
    return PreparedObservations((x0, y0, x1, y1), transform, tuple(tiles), (len(xs), len(ys)))


def known_rectangle(mask):
    """Return the true rectangle as canvas xyxy, or None when empty.

    Reject nonrectangular masks: the local decoder only supports rectangular
    observation boundaries and must never see holes as known evidence.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError('known mask must be a two-dimensional boolean array')
    # Find occupied rows/columns without materializing coordinates for
    # every known pixel (typically nearly the entire model canvas).
    ys = np.flatnonzero(mask.any(axis=1))
    if not len(ys):
        return None
    xs = np.flatnonzero(mask.any(axis=0))
    box = (int(xs[0]), int(ys[0]), int(xs[-1] + 1), int(ys[-1] + 1))
    x0, y0, x1, y1 = box
    if int(mask.sum()) != (x1-x0)*(y1-y0):
        raise ValueError('known mask must be rectangular')
    return box


def observation_from_prepared(
    tile, full_fields, *, input_array=None, input_representation=None,
    interpolate_frequency=False,
):
    """Decode the known rectangle and retain full model-canvas artifacts.

    ``full_fields`` contains nine activated channels in model-input coordinates.
    The returned observation box and fields use scaled-crop coordinates and
    rectangle-local coordinates respectively. For an empty rectangle, fields
    and transform are None and the zero-area box carries no fusion evidence.
    Input artifacts default to the prepared RGB canvas in HWC uint8 form.
    """
    from .tiles import TileObservation, decode_phase, validate_phase

    values = np.asarray(full_fields)
    width, height = tile.image.size
    if values.shape != (CHANNEL_COUNT, height, width):
        raise ValueError('full fields must match the nine-channel model canvas')
    from .decoder import _fields
    _fields(values)
    if input_array is None:
        input_array = np.asarray(tile.image).copy()
        input_representation = 'RGB HWC uint8'
    box = known_rectangle(tile.known_mask)
    if box is None:
        x, y = tile.box[:2]
        return TileObservation((x, y, x, y), None, False, ('empty known rectangle',),
                               input_array=input_array, full_fields=values,
                               input_representation=input_representation)
    x0, y0, x1, y1 = box
    w, h = x1-x0, y1-y0
    effective_box = (tile.box[0]+x0, tile.box[1]+y0, tile.box[0]+x1, tile.box[1]+y1)
    fields = values[:, y0:y1, x0:x1]
    transform = ImageTransform((w, h), (w, h), (width, height), (x0, y0))
    decoded = checked = None
    if min(w, h) < 2:
        reasons = ('known rectangle too small for decoding',)
    else:
        if interpolate_frequency:
            from dataclasses import replace
            from time import perf_counter

            from .decoder import DecoderSettings, _decode_phase_validated
            from .validation import _validate_phase_validated

            # The complete canvas was validated above. The known rectangle is
            # a view, so internal decode/validation need not rescan it.
            numerical = np.asarray(fields, dtype=np.float32)
            decoded = _decode_phase_validated(numerical, DecoderSettings(refinement="interpolated"))
            started = perf_counter()
            checked = _validate_phase_validated(
                numerical, decoded.hypotheses[0], decoder_status=decoded.status,
            ) if decoded.hypotheses else None
            timings = {**decoded.timings_ms, "validation": (perf_counter() - started) * 1000}
            # Retain the old search when interpolation does not establish a
            # reliable local lattice. Do not relax any reliability threshold.
            if checked is None or not checked.local_accepted:
                started = perf_counter()
                fallback = _decode_phase_validated(numerical, DecoderSettings())
                validation_start = perf_counter()
                checked = _validate_phase_validated(
                    numerical, fallback.hypotheses[0], decoder_status=fallback.status,
                ) if fallback.hypotheses else None
                for key, value in fallback.timings_ms.items():
                    timings[key] = timings.get(key, 0.0) + value
                timings["validation"] += (perf_counter() - validation_start) * 1000
                timings["fallback"] = (perf_counter() - started) * 1000
                decoded = fallback
            decoded = replace(decoded, timings_ms=timings)
        else:
            decoded = decode_phase(fields)
            checked = validate_phase(fields, decoded.hypotheses[0], decoder_status=decoded.status) if decoded.hypotheses else None
        reasons = checked.local_reasons if checked else decoded.reasons
    return TileObservation(effective_box, decoded.hypotheses[0] if decoded and decoded.hypotheses else None,
                           bool(checked and checked.local_accepted), reasons, fields,
                           input_array=input_array, input_transform=transform, full_fields=values,
                           decoding=decoded, local_validation=checked, input_representation=input_representation,
                           resize_method='bilinear')
