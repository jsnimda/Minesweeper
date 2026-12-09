"""Collective directional searches from a boundary-aware initial tile plan.

Move each expected side's entire row or column together. Each initial
tile/side chain contributes at most one recovered measurement. Batch unique
retry observations across active sides and retain their spatial evidence.
"""
from collections import Counter
from dataclasses import dataclass, field, replace
import math
from numbers import Real

import numpy as np
from PIL import Image

from .boundary_planning import BoundaryTilePlan
from .boundary_snap import BoundaryPeak, extract_boundary_peak, extract_projected_boundary_peak
from .decoder import DecoderSettings, _fields
from .observation_planning import PreparedTile, known_rectangle, prepare_observations
from .occupancy_evidence import CLOSE_EDGE, MOVEMENT_SIDES, occupancy_movement_statistics
from .phase_evidence import CompactPrediction, validate_compact_prediction


SEARCH_STRIDE = 0.70
GROUP_AGREEMENT_PITCH_FRACTION = 0.25
MAX_SEARCH_MOVEMENTS = 3

_SIDES = MOVEMENT_SIDES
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
    compact_prediction: CompactPrediction | None = None

    @property
    def occupancy(self):
        if self.compact_prediction is not None:
            return self.compact_prediction.occupancy
        return None if self.full_fields is None else self.full_fields[4]

    @property
    def occupancy_statistics(self):
        return None if self.compact_prediction is None else self.compact_prediction.occupancy_statistics

    def boundary_peak(self, side):
        index = _SIDES.index(side)
        if self.compact_prediction is not None:
            return extract_projected_boundary_peak(
                self.compact_prediction.boundaries[index], side,
                known_mask=self.prepared.known_mask,
            )
        return extract_boundary_peak(
            self.full_fields[5 + index], side, known_mask=self.prepared.known_mask,
        )

    @property
    def predicted(self):
        return self.compact_prediction is not None or self.full_fields is not None


@dataclass(frozen=True)
class BoundarySearchAttempt:
    observation_index: int
    peak: BoundaryPeak | None
    movement: str | None  # Individual requested movement.
    group_movement: str | None = None  # Actual scheduled group movement.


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


def _next_movement(side, peak, occupancy, known, *, statistics=None):
    """Return a direction or None; a missing peak never casts a vote.

    Use the expected side's outward-facing known strip (10% of the known
    extent). Occupied exterior-facing pixels suggest outward continuation;
    mostly exterior occupancy suggests inward search. A visible transition
    with insufficient boundary evidence need not imply either direction.
    These occupancy heuristics are provisional, not acceptance thresholds.
    """
    axis = _axis(side)
    size = known.shape[1 - axis]
    if peak is not None:
        if peak.physical_position < CLOSE_EDGE * size:
            return "left" if axis == 0 else "top"
        if peak.physical_position > (1 - CLOSE_EDGE) * size:
            return "right" if axis == 0 else "bottom"
        return None
    if not known.any():
        return None
    if statistics is None:
        statistics = occupancy_movement_statistics(occupancy, known)
    if float(statistics[1 + _SIDES.index(side)]) >= 0.5:
        return side
    if float(statistics[0]) < 0.5:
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
    fields = input_array = compact = None
    if isinstance(prediction, CompactPrediction):
        compact = validate_compact_prediction(prediction, tile.known_mask.shape)
    elif prediction is not None:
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
        compact_prediction=compact,
    )


def _infer_observations(tiles, predict, input_representation, predict_batch=None, predict_compact_batch=None):
    """Infer known tiles in order; preserve empty entries and per-tile transforms."""
    known = [bool(tile.known_mask.any()) for tile in tiles]
    canvases = [np.asarray(tile.image) for tile, valid in zip(tiles, known) if valid]
    if predict_compact_batch is not None and canvases:
        masks = [tile.known_mask for tile, valid in zip(tiles, known) if valid]
        predictions = list(predict_compact_batch(canvases, masks))
    elif predict_batch is not None and canvases:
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


def extend_boundary_observations(
    search, tiles, predict, *, input_representation=None, predict_batch=None, predict_compact_batch=None,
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
    observations.extend(_infer_observations(pending, predict, input_representation, predict_batch, predict_compact_batch))
    calls = len(pending)
    return replace(
        search,
        observations=tuple(observations),
        model_calls=search.model_calls + calls,
        additional_model_calls=search.additional_model_calls + calls,
        reused_observations=search.reused_observations + reused,
    )


@dataclass
class _ChainState:
    initial_index: int
    side: str
    attempts: list[BoundarySearchAttempt] = field(default_factory=list)
    source_position: float | None = None
    status: str = "ambiguous_occupancy"

    def finish(self):
        return BoundarySearchChain(
            initial_index=self.initial_index,
            side=self.side,
            attempts=tuple(self.attempts),
            status=self.status,
            source_position=self.source_position,
        )


@dataclass
class _GroupState:
    side: str
    members: list[_ChainState]
    indices: tuple[int, ...]
    visited: set[tuple]
    active: bool = True


def _agreeing_majority(group, tolerance):
    """Count unique initial tiles and distinct recovered observations only.

    A strict majority must fit inside one physical-position interval. Keep
    every actual recovered vote, including outliers, for final lattice snapping.
    """
    required = len({member.initial_index for member in group.members}) // 2 + 1
    recovered = {
        member.attempts[-1].observation_index: member.source_position
        for member in group.members if member.source_position is not None
    }
    positions = sorted(recovered.values())
    return any(
        positions[i + required - 1] - positions[i] <= tolerance
        for i in range(len(positions) - required + 1)
    )


def _group_movement(group):
    # Unresolved members without usable evidence abstain, but are included in
    # the denominator. Duplicate observation identities cannot outvote others.
    requests = {
        member.attempts[-1].observation_index: member.attempts[-1].movement
        for member in group.members if member.source_position is None
    }
    counts = Counter(direction for direction in requests.values() if direction is not None)
    movement, count = max(counts.items(), key=lambda item: item[1], default=(None, 0))
    return movement if count * 2 > len(requests) else None


def search_boundaries(
    image,
    plan: BoundaryTilePlan,
    predict,
    *,
    scale: float,
    input_representation=None,
    predict_batch=None,
    predict_compact_batch=None,
    reference_pitch=None,
) -> BoundarySearchResult:
    """Search the four expected sides collectively, batching by iteration.

    ``predict`` accepts RGB HWC uint8 and returns nine activated fields or
    (fields, input_array). ``predict_batch`` accepts ordered RGB canvases.
    ``predict_compact_batch`` accepts the same canvases and their known masks,
    returning compact phase/boundary evidence, occupancy movement statistics
    and the dense occupancy map for final validation.
    Each side moves its entire initial row/column by 70% of the canvas at
    most three times. Unclipped retries preserve black padding and known
    masks. Unique geometries share a prediction across all sides and rounds.

    A strict majority of distinct initial tiles with agreeing central peaks
    stops a side. Agreement uses a quarter of the preliminary source pitch
    (or the minimum supported working pitch converted to source units for
    standalone callers). Otherwise a strict majority of unresolved distinct
    observations must request the same direction. No direction is forced on
    ties. Recovered measurements are frozen, not counted again on later
    shifts; unresolved members of a resolved group do not invent votes.
    Final snapping, disagreement and coverage validation remain unchanged.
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

    if reference_pitch is None:
        reference_pitch = (DecoderSettings().min_pitch / scale,) * 2
    if (len(reference_pitch) != 2
            or any(not math.isfinite(pitch) or pitch <= 0 for pitch in reference_pitch)):
        raise ValueError("reference pitch must contain two positive finite values")

    observations = []
    cache = {}
    peak_cache = {}
    model_calls = reused = 0

    def observe_batch(requested):
        nonlocal model_calls, reused
        indices = []
        pending = []
        for tile in requested:
            key = _key(tile)
            if key in cache:
                reused += 1
            else:
                cache[key] = len(observations) + len(pending)
                pending.append(tile)
            indices.append(cache[key])
        inferred = _infer_observations(pending, predict, input_representation, predict_batch, predict_compact_batch)
        observations.extend(inferred)
        model_calls += sum(observation.predicted for observation in inferred)
        return tuple(indices)

    initial_indices = observe_batch(tiles)
    initial_model_calls = model_calls
    chains = [
        _ChainState(initial_index, side)
        for initial_index, sides in zip(initial_indices, plan.expected_sides)
        for side in sides
    ]
    groups = []
    for side in _SIDES:
        members = [chain for chain in chains if chain.side == side]
        if members:
            indices = tuple(member.initial_index for member in members)
            groups.append(_GroupState(side, members, indices, {indices}))

    for step in range(MAX_SEARCH_MOVEMENTS + 1):
        pending_groups = []
        requested = []
        for group in groups:
            if not group.active:
                continue
            side = group.side
            axis = _axis(side)
            for member, index in zip(group.members, group.indices):
                if member.source_position is not None:
                    continue
                observation = observations[index]
                tile = observation.prepared
                occupancy = observation.occupancy
                if occupancy is None:
                    member.attempts.append(BoundarySearchAttempt(index, None, None))
                    member.status = "no_known_pixels"
                    continue
                peak_key = (index, side)
                if peak_key not in peak_cache:
                    peak_cache[peak_key] = observation.boundary_peak(side)
                peak = peak_cache[peak_key]
                movement = _next_movement(
                    side, peak, occupancy, tile.known_mask,
                    statistics=observation.occupancy_statistics,
                )
                member.attempts.append(BoundarySearchAttempt(index, peak, movement))
                member.status = "ambiguous_occupancy"
                if movement is None and peak is not None:
                    point = (peak.physical_position, 0) if axis == 0 else (0, peak.physical_position)
                    member.source_position = float(tile.input_to_screen(point)[axis])
                    member.status = "recovered"

            unresolved = [member for member in group.members if member.source_position is None]
            if not unresolved:
                group.active = False
                continue
            tolerance = GROUP_AGREEMENT_PITCH_FRACTION * reference_pitch[axis]
            if _agreeing_majority(group, tolerance):
                for member in unresolved:
                    member.status = "group_resolved"
                group.active = False
                continue
            movement = _group_movement(group)
            if movement is None:
                for member in unresolved:
                    if member.attempts[-1].movement is not None:
                        member.status = "conflicting_movement"
                group.active = False
                continue
            if step == MAX_SEARCH_MOVEMENTS:
                for member in unresolved:
                    member.status = "movement_limit"
                group.active = False
                continue

            candidates = []
            for index in group.indices:
                tile = observations[index].prepared
                retry = prepare_observations(
                    image,
                    _shifted_box(tile, movement, scale),
                    scale=scale,
                    tile_size=tile.image.size,
                    overlap=0,
                )
                if retry.layout != (1, 1):
                    raise RuntimeError("boundary retry exceeded model input")
                candidates.append(retry.tiles[0])
            if not any(candidate.known_mask.any() for candidate in candidates):
                for member in unresolved:
                    member.status = "no_known_pixels"
                group.active = False
                continue
            previous = tuple(cache.get(_key(candidate)) for candidate in candidates)
            if previous in group.visited:
                for member in unresolved:
                    member.status = "repeated_observation"
                group.active = False
                continue
            for member in unresolved:
                member.attempts[-1] = replace(member.attempts[-1], group_movement=movement)
            pending_groups.append((group, len(requested), len(candidates)))
            requested.extend(candidates)
        if not pending_groups:
            break
        # All sides choose movements using the preceding round's predictions.
        # Reserve unique identities before invoking the shared batched predictor.
        indices = observe_batch(requested)
        for group, start, count in pending_groups:
            group.indices = indices[start:start + count]
            group.visited.add(group.indices)

    return BoundarySearchResult(
        observations=tuple(observations),
        chains=tuple(chain.finish() for chain in chains),
        initial_indices=initial_indices,
        model_calls=model_calls,
        additional_model_calls=model_calls - initial_model_calls,
        reused_observations=reused,
    )
