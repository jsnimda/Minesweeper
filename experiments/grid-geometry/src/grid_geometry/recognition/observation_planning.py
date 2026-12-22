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
from ..preprocessing import DEFAULT_CANVAS_SIZE, ImageTransform
from .inference_policy import FULL_TILES, SPARSE_TILES, validate_inference_policy
from .tile_layout import adaptive_tile_starts, five_point_starts


class TileCoordinates:
    """Coordinate mapping shared by prepared tiles and recorded sampling data."""

    box: tuple[int, int, int, int]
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
class PreparedTile(TileCoordinates):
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


@dataclass(frozen=True)
class PreparedObservations:
    """Tile boxes give the actual positions in the resized raster.

    Only complete rectangles have a layout. For subsampled plans the full
    dimensions are retained separately as reference_layout.
    """
    requested_box: tuple[int, int, int, int]
    transform: ImageTransform
    tiles: tuple[PreparedTile, ...]
    layout: tuple[int, int] | None
    inference_policy: str = FULL_TILES
    reference_layout: tuple[int, int] | None = None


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


def resize_requested_crop(image, requested_box, resized_size):
    """Convert to RGB and resize an integer crop with black off-image padding."""
    source = (image if image.mode == "RGB" else image.convert("RGB")).crop(requested_box)
    return source if resized_size == source.size else source.resize(resized_size, Image.Resampling.BILINEAR)


def render_tile_canvas(scaled, box, tile_size):
    """Place a scaled-crop tile at the top left of a black RGB model canvas."""
    canvas = Image.new('RGB', tile_size)
    canvas.paste(scaled.crop(box), (0, 0))
    return canvas


def prepare_observations(image, requested_box, *, scale=1., tile_size=DEFAULT_CANVAS_SIZE,
                         overlap=0, inference_policy=FULL_TILES):
    """Extract an unclipped crop and prepare adaptive fixed-size model inputs.

    The source is always the supplied original screenshot. The requested box
    has integer pixel edges and can lie partly or wholly outside it. ``overlap``
    is a pixel count applied to both axes. This function does not decode fields.
    """
    validate_inference_policy(inference_policy)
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
    scaled = resize_requested_crop(image, (x0, y0, x1, y1), resized)
    kx0, ky0 = max(0, -x0), max(0, -y0)
    kx1, ky1 = min(width, image.width-x0), min(height, image.height-y0)
    kx = _known_axis(width, resized[0], kx0, kx1)
    ky = _known_axis(height, resized[1], ky0, ky1)
    xs = adaptive_tile_starts(resized[0], tw, overlap)
    ys = adaptive_tile_starts(resized[1], th, overlap)
    layout = (len(xs), len(ys))
    reference_layout = None
    if inference_policy == SPARSE_TILES and len(xs) * len(ys) > 5:
        starts = five_point_starts(xs[-1], ys[-1])
        reference_layout, layout = layout, None
    else:
        starts = ((x, y) for y in ys for x in xs)
    tiles = []
    for x, y in starts:
        right, bottom = min(x+tw, resized[0]), min(y+th, resized[1])
        box = (x, y, right, bottom)
        canvas = render_tile_canvas(scaled, box, (tw, th))
        mask = np.zeros((th, tw), dtype=bool)
        mask[:bottom-y, :right-x] = ky[y:bottom, None] & kx[None, x:right]
        tiles.append(PreparedTile(box, canvas, mask, transform, (x0, y0, x1, y1)))
    return PreparedObservations((x0, y0, x1, y1), transform, tuple(tiles), layout,
                                inference_policy, reference_layout)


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
