"""Bounded directional searches from a boundary-aware initial tile plan.

Search only expected sides. Each initial tile/side chain contributes at most
one recovered measurement, and retries never create new search chains. Keep
all unique observations for later lattice consensus and coverage accounting.
"""
from dataclasses import dataclass, replace
import math
from numbers import Real

import numpy as np
from PIL import Image

from .boundary_planning import BoundaryTilePlan
from .boundary_snap import BoundaryPeak, extract_boundary_peak
from .decoder import _fields
from .observation_planning import PreparedTile, known_rectangle, prepare_observations


CLOSE_EDGE = 0.10
SEARCH_STRIDE = 0.50
MAX_SEARCH_MOVEMENTS = 3

_SIDES = ("left", "right", "top", "bottom")
_OPPOSITE = {
    "left": "right",
    "right": "left",
    "top": "bottom",
    "bottom": "top",
}


@dataclass(frozen=True)
class BoundarySearchObservation:
    prepared: PreparedTile
    full_fields: np.ndarray | None
    input_array: np.ndarray | None = None
    input_representation: str | None = None


@dataclass(frozen=True)
class BoundarySearchAttempt:
    observation_index: int
    peak: BoundaryPeak | None
    movement: str | None  # Requested movement; may be blocked by a search limit.


@dataclass(frozen=True)
class BoundarySearchChain:
    initial_index: int
    side: str
    attempts: tuple[BoundarySearchAttempt, ...]
    status: str
    source_position: float | None = None

    @property
    def recovered(self):
        return self.status == "recovered"


@dataclass(frozen=True)
class BoundarySearchResult:
    observations: tuple[BoundarySearchObservation, ...]
    chains: tuple[BoundarySearchChain, ...]
    initial_indices: tuple[int, ...]
    model_calls: int
    additional_model_calls: int
    reused_observations: int


def _axis(side):
    return 0 if side in ("left", "right") else 1


def _next_movement(side, peak, occupancy, known):
    """Return a direction or None; a missing peak never casts a vote.

    Use the expected side's outward-facing known strip (10% of the known
    extent). Occupied exterior-facing pixels suggest outward continuation;
    mostly exterior occupancy suggests inward search. A visible transition
    with insufficient boundary evidence need not imply either direction.
    These occupancy heuristics are provisional, not acceptance thresholds.
    """
    axis = _axis(side)
    size = occupancy.shape[1 - axis]
    if peak is not None:
        if peak.physical_position < CLOSE_EDGE * size:
            return "left" if axis == 0 else "top"
        if peak.physical_position > (1 - CLOSE_EDGE) * size:
            return "right" if axis == 0 else "bottom"
        return None
    box = known_rectangle(known)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    values = occupancy[y0:y1, x0:x1]
    if axis == 1:
        values = values.T
    width = max(1, math.ceil(CLOSE_EDGE * values.shape[1]))
    strip = values[:, :width] if side in ("left", "top") else values[:, -width:]
    if float(strip.mean()) >= 0.5:
        return side
    if float(values.mean()) < 0.5:
        return _OPPOSITE[side]
    return None


def _source_canvas(tile):
    width, height = tile.image.size
    return tuple(float(v) for v in tile.input_to_screen((0, 0, width, height)))


def _key(tile):
    # Geometric identity at the actual input-to-source scale. Round only
    # floating arithmetic noise from equivalent affine transforms.
    return (
        tile.image.size,
        tuple(round(v, 9) for v in _source_canvas(tile)),
        known_rectangle(tile.known_mask),
    )


def _shifted_box(tile, movement, scale):
    width, height = tile.image.size
    left, top, _, _ = _source_canvas(tile)
    source_width = max(1, round(width / scale))
    source_height = max(1, round(height / scale))
    axis = _axis(movement)
    stride = max(1, round((source_width, source_height)[axis] * SEARCH_STRIDE))
    sign = -1 if movement in ("left", "top") else 1
    x, y = round(left), round(top)
    if axis == 0:
        x += sign * stride
    else:
        y += sign * stride
    return x, y, x + source_width, y + source_height


def _observation(tile, prediction, input_representation):
    fields = input_array = None
    if prediction is not None:
        fields, input_array = prediction if isinstance(prediction, tuple) else (prediction, None)
        fields = _fields(fields)
        width, height = tile.image.size
        if fields.shape[1:] != (height, width):
            raise ValueError("prediction shape must match model canvas")
    return BoundarySearchObservation(
        prepared=tile,
        full_fields=fields,
        input_array=input_array,
        input_representation=input_representation,
    )


def _infer_observations(tiles, predict, input_representation, predict_batch=None):
    """Infer known tiles in order; preserve empty entries and per-tile transforms."""
    known = [bool(tile.known_mask.any()) for tile in tiles]
    canvases = [np.asarray(tile.image) for tile, valid in zip(tiles, known) if valid]
    if predict_batch is not None and canvases:
        predictions = list(predict_batch(canvases))
    else:
        predictions = [predict(canvas) for canvas in canvases]
    if len(predictions) != len(canvases) or any(value is None for value in predictions):
        raise ValueError("predictor must return one prediction per known canvas")
    pending = iter(predictions)
    return tuple(
        _observation(tile, next(pending) if valid else None, input_representation)
        for tile, valid in zip(tiles, known)
    )


def _infer_observation(tile, predict, input_representation):
    return _infer_observations((tile,), predict, input_representation)[0]


def extend_boundary_observations(
    search, tiles, predict, *, input_representation=None, predict_batch=None,
):
    """Append coverage-only tiles, retaining search chains and initial indices.

    Reuse the same geometric cache contract as directed search. Additional
    observations do not initiate searches or contribute boundary votes.
    Counts describe calls to the supplied predictor (which may itself cache).
    """
    observations = list(search.observations)
    cache = {_key(observation.prepared) for observation in observations}
    reused = 0
    pending = []
    for tile in tiles:
        key = _key(tile)
        if key in cache:
            reused += 1
            continue
        if not tile.known_mask.any():
            continue
        pending.append(tile)
        cache.add(key)
    observations.extend(_infer_observations(pending, predict, input_representation, predict_batch))
    calls = len(pending)
    return replace(
        search,
        observations=tuple(observations),
        model_calls=search.model_calls + calls,
        additional_model_calls=search.additional_model_calls + calls,
        reused_observations=search.reused_observations + reused,
    )


def search_boundaries(
    image,
    plan: BoundaryTilePlan,
    predict,
    *,
    scale: float,
    input_representation=None,
    predict_batch=None,
) -> BoundarySearchResult:
    """Infer initial tiles, then search each expected side independently.

    ``predict`` follows the existing adaptive predictor contract: RGB HWC
    uint8 canvas -> nine activated fields, or (fields, input_array). No YOLO
    coordinates or ground truth are needed. Retries use the original image
    at the selected nominal scale, retaining their individual actual transforms
    and masks. Do not infer empty tiles. Reuse geometric tile identities
    with identical known support within this invocation (assuming a
    deterministic predictor). Optional ``predict_batch`` receives ordered
    RGB canvases for initial tiles; directed retries remain sequential.

    A chain permits at most three half-observation movements in total, even
    if its direction changes. A recovered peak lies within the central 80%
    of the canvas; it is a measurement, not a confirmed physical termination.
    Near-edge attempts are retained but do not cast additional votes. The
    caller must still deduplicate terminal observation/side pairs across
    chains, establish lattice consensus, and validate rectangle coverage.
    """
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        raise ValueError("image must be an RGB PIL image")
    if not isinstance(plan, BoundaryTilePlan) or not callable(predict):
        raise ValueError("invalid boundary plan or predictor")
    if (not isinstance(scale, Real) or isinstance(scale, bool)
            or not math.isfinite(scale) or not 0 < scale <= 1):
        raise ValueError("scale must be finite and in (0, 1]")
    tiles = plan.prepared.tiles
    if len(tiles) != len(plan.expected_sides) or not tiles:
        raise ValueError("expected sides must match initial tiles")
    for sides in plan.expected_sides:
        if any(side not in _SIDES for side in sides) or len(set(sides)) != len(sides):
            raise ValueError("invalid expected sides")

    observations = []
    cache = {}
    peak_cache = {}
    model_calls = reused = 0

    def observe(tile):
        nonlocal model_calls, reused
        key = _key(tile)
        if key in cache:
            reused += 1
            return cache[key]
        observation = _infer_observation(tile, predict, input_representation)
        model_calls += int(observation.full_fields is not None)
        index = len(observations)
        observations.append(observation)
        cache[key] = index
        return index

    # Reserve stable indices before batched inference; duplicates and empty
    # canvases never consume an additional model input.
    initial_indices = []
    pending = []
    for tile in tiles:
        key = _key(tile)
        if key in cache:
            reused += 1
        else:
            cache[key] = len(pending)
            pending.append(tile)
        initial_indices.append(cache[key])
    observations.extend(_infer_observations(pending, predict, input_representation, predict_batch))
    initial_indices = tuple(initial_indices)
    model_calls = sum(observation.full_fields is not None for observation in observations)
    initial_model_calls = model_calls
    chains = []
    for initial_index, sides in zip(initial_indices, plan.expected_sides):
        for side in sides:
            index = initial_index
            visited = {index}
            attempts = []
            source_position = None
            for step in range(MAX_SEARCH_MOVEMENTS + 1):
                observation = observations[index]
                tile = observation.prepared
                fields = observation.full_fields
                if fields is None:
                    attempts.append(BoundarySearchAttempt(index, None, None))
                    status = "no_known_pixels"
                    break
                peak_key = (index, side)
                if peak_key not in peak_cache:
                    peak_cache[peak_key] = extract_boundary_peak(
                        fields[5 + _SIDES.index(side)],
                        side,
                        known_mask=tile.known_mask,
                    )
                peak = peak_cache[peak_key]
                movement = _next_movement(side, peak, fields[4], tile.known_mask)
                attempts.append(BoundarySearchAttempt(index, peak, movement))
                if movement is None:
                    if peak is None:
                        status = "ambiguous_occupancy"
                    else:
                        axis = _axis(side)
                        point = (peak.physical_position, 0) if axis == 0 else (0, peak.physical_position)
                        source_position = float(tile.input_to_screen(point)[axis])
                        status = "recovered"
                    break
                if step == MAX_SEARCH_MOVEMENTS:
                    status = "movement_limit"
                    break
                box = _shifted_box(tile, movement, scale)
                retry = prepare_observations(
                    image,
                    box,
                    scale=scale,
                    tile_size=tile.image.size,
                    overlap=0,
                )
                if retry.layout != (1, 1):
                    raise RuntimeError("boundary retry exceeded model input")
                candidate = retry.tiles[0]
                # Reframing existing pixels can improve a near-edge peak.
                # Keep the regular stride and black padding; stop only when
                # there is no known screenshot evidence left.
                if not candidate.known_mask.any():
                    status = "no_known_pixels"
                    break
                previous_index = cache.get(_key(candidate))
                if previous_index in visited:
                    status = "repeated_observation"
                    break
                index = observe(candidate)
                visited.add(index)
            chains.append(BoundarySearchChain(
                initial_index=initial_index,
                side=side,
                attempts=tuple(attempts),
                status=status,
                source_position=source_position,
            ))
    return BoundarySearchResult(
        observations=tuple(observations),
        chains=tuple(chains),
        initial_indices=initial_indices,
        model_calls=model_calls,
        additional_model_calls=model_calls - initial_model_calls,
        reused_observations=reused,
    )
