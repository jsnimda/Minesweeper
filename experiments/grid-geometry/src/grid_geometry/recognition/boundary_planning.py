"""Initial observation planning for boundary-first recognition.

The detection box initializes the plan only. Expected side labels describe
which directions to investigate, not confirmed physical terminations.
"""
from dataclasses import dataclass
import math
from numbers import Real

from ..geometry import coordinate_array, validate_size
from ..preprocessing import DEFAULT_CANVAS_SIZE
from .adaptive_search import SearchSettings, search_lattice
from .inference_policy import FULL_TILES
from .observation_planning import PreparedObservations, prepare_observations


PREFERRED_MAX_PITCH = 32.0
EXTERIOR_MARGIN = 0.15
MINIMUM_OVERLAP = 0


@dataclass(frozen=True)
class BoundaryTilePlan:
    prepared: PreparedObservations
    expected_sides: tuple[tuple[str, ...], ...]


def search_boundary_lattice(
    image,
    detection_box,
    padding,
    predict,
    settings=SearchSettings(),
):
    """Prefer 16–32 px with the default halving sequence; retain valid fallbacks.

    A valid pitch smaller than 16 px is acceptable without further downscaling,
    including when the estimate crosses 32 px between adjacent scales. If
    no preferred scale succeeds, retain the last valid larger-pitch trial.
    The compact lattice estimator uses the existing supported pitch range and
    search limits, without requiring local rectangle validation.
    """
    return search_lattice(
        image,
        detection_box,
        padding,
        predict,
        settings,
        preferred_max_pitch=PREFERRED_MAX_PITCH,
    )


def _expanded_axis(lo, hi, tile, scale):
    margin = tile * EXTERIOR_MARGIN / scale
    start, end = math.floor(lo - margin), math.ceil(hi + margin)
    # For a small board, use real surrounding screenshot pixels rather than
    # top-left-aligning a short crop on a mostly artificial black canvas.
    minimum_length = math.floor(tile / scale)
    if end - start < minimum_length:
        start = math.floor((start + end - minimum_length) / 2)
        end = start + minimum_length
    return start, end


def prepare_boundary_observations(
    image,
    detection_box,
    *,
    scale=1.0,
    tile_size=DEFAULT_CANVAS_SIZE,
    inference_policy=FULL_TILES,
) -> BoundaryTilePlan:
    """Expand an approximate box and assign expected sides to perimeter tiles.

    The 15% exterior margin is in model coordinates. A one-tile axis is
    centered with at least the requested margin on both ends. Off-screen
    pixels remain unknown through the existing preparation path. Evenly
    spaced tiles use zero minimum overlap, not necessarily zero actual overlap.
    The same side can be visible in other tiles; these initial assignments
    indicate the search directions, not an assertion about visibility.
    """
    values = coordinate_array(detection_box, name="detection box")
    if values.shape != (4,) or values[2] <= values[0] or values[3] <= values[1]:
        raise ValueError("invalid detection box")
    if (
        not isinstance(scale, Real)
        or isinstance(scale, bool)
        or not math.isfinite(scale)
        or not 0 < scale <= 1
    ):
        raise ValueError("scale must be finite and in (0, 1]")
    tw, th = validate_size(tile_size, name="tile size")
    left, right = _expanded_axis(values[0], values[2], tw, scale)
    top, bottom = _expanded_axis(values[1], values[3], th, scale)
    prepared = prepare_observations(
        image,
        (left, top, right, bottom),
        scale=scale,
        tile_size=(tw, th),
        overlap=MINIMUM_OVERLAP,
        inference_policy=inference_policy,
    )
    # Assign all coincident sides, including both ends of a one-tile axis.
    width, height = prepared.transform.resized_size
    sides = []
    for tile in prepared.tiles:
        x0, y0, x1, y1 = tile.box
        expected = []
        if x0 == 0:
            expected.append("left")
        if x1 == width:
            expected.append("right")
        if y0 == 0:
            expected.append("top")
        if y1 == height:
            expected.append("bottom")
        # Sparse votes come only from corners and tiles spanning an axis.
        # A center can touch one edge when rounding one pixel of travel.
        if prepared.layout is None and len(expected) == 1:
            expected.clear()
        sides.append(tuple(expected))
    return BoundaryTilePlan(prepared, tuple(sides))
