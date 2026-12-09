"""Compose preliminary lattice search with adaptive tiled global recognition."""
from dataclasses import dataclass, field
import math
from time import perf_counter

import numpy as np

from ..geometry import coordinate_array, validate_size
from ..preprocessing import DEFAULT_CANVAS_SIZE
from ..representation import CHANNEL_COUNT
from .adaptive_search import SearchSettings, SourceLattice, search_lattice
from .global_geometry import GlobalGeometry, GlobalSettings, recognize_global
from .observation_planning import prepare_observations, observation_from_prepared


@dataclass(frozen=True)
class AdaptiveSettings:
    search: SearchSettings = field(default_factory=SearchSettings)
    tile_size: tuple[int, int] = DEFAULT_CANVAS_SIZE
    overlap: int = 96
    reuse_preliminary: bool = True

    def __post_init__(self):
        object.__setattr__(self, 'tile_size', validate_size(self.tile_size, name='tile size'))
        if not isinstance(self.search, SearchSettings):
            raise ValueError('search must be SearchSettings')
        if type(self.overlap) is not int or not 0 <= self.overlap < min(self.tile_size):
            raise ValueError('overlap must be a nonnegative integer smaller than both tile dimensions')
        if type(self.reuse_preliminary) is not bool:
            raise ValueError('reuse_preliminary must be boolean')


@dataclass(frozen=True)
class AdaptiveResult:
    status: str
    search: object
    selected_scale: float | None = None
    final_crop: tuple[int, int, int, int] | None = None
    pitch_padding: tuple[int, int] | None = None
    plan: object | None = None
    observations: tuple = ()
    prediction_sources: tuple[str, ...] = ()
    final_model_calls: int = 0
    reused_predictions: int = 0
    global_result: object | None = None
    candidate_geometry: GlobalGeometry | None = None
    accepted_geometry: GlobalGeometry | None = None
    final_lattice: SourceLattice | None = None
    reasons: tuple[str, ...] = ()
    search_ms: float = 0.
    final_preparation_ms: float = 0.
    final_observation_ms: float = 0.
    global_ms: float = 0.
    physical_sides: dict = field(default_factory=dict)

    @property
    def actual_scale(self):
        if self.plan is None:
            return None
        return self.plan.transform.scale_x, self.plan.transform.scale_y


def _screen_geometry(geometry, transform, crop):
    if geometry is None:
        return None
    return GlobalGeometry(np.asarray(geometry.x_edges) / transform.scale_x + crop[0],
                          np.asarray(geometry.y_edges) / transform.scale_y + crop[1],
                          geometry.x_indices, geometry.y_indices)


def _screen_lattice(lattice, transform, crop):
    if lattice is None:
        return None
    return SourceLattice(lattice.origin_x / transform.scale_x + crop[0],
                         lattice.origin_y / transform.scale_y + crop[1],
                         lattice.pitch_x / transform.scale_x, lattice.pitch_y / transform.scale_y)



def _screen_physical_sides(boundaries, transform, crop):
    """Translate joint side measurements from scaled crop to source coordinates."""
    result = {}
    for side, evidence in boundaries.items():
        value = evidence.get("physical_position")
        scale, offset = ((transform.scale_x, crop[0]) if side in ("left", "right")
                         else (transform.scale_y, crop[1]))
        result[side] = {
            **evidence,
            "physical_position": None if value is None else value / scale + offset,
        }
    return result


def recognize_adaptive(image, detection_box, initial_padding, predict, *,
                       settings=AdaptiveSettings(), global_settings=GlobalSettings(), input_representation=None):
    """Run search then final tiled recognition; predictor contract matches search.

    Reuse assumes the same callable and deterministic preprocessing/model state
    during this invocation. Set reuse_preliminary=False for stateful predictors.
    Only exact RGB canvas matches are reused, and local observations are always
    rebuilt with the final tile's mask and coordinate metadata.
    """
    if not isinstance(settings, AdaptiveSettings) or not isinstance(global_settings, GlobalSettings):
        raise ValueError('invalid adaptive or global settings')
    start = perf_counter()
    search_kwargs = {} if input_representation is None else {'input_representation': input_representation}
    search = search_lattice(image, detection_box, initial_padding, predict, settings.search, **search_kwargs)
    search_ms = (perf_counter()-start)*1000
    if search.termination != 'accepted' or search.lattice is None or search.selected_scale is None:
        return AdaptiveResult('search_unresolved', search, reasons=(search.termination,), search_ms=search_ms)
    values = coordinate_array(detection_box, name='detection box')
    px, py = math.ceil(search.lattice.pitch_x), math.ceil(search.lattice.pitch_y)
    if px < 1 or py < 1:
        raise ValueError('search returned invalid lattice pitch')
    crop = (math.floor(values[0]-px), math.floor(values[1]-py),
            math.ceil(values[2]+px), math.ceil(values[3]+py))
    start = perf_counter()
    plan = prepare_observations(image, crop, scale=search.selected_scale,
                                tile_size=settings.tile_size, overlap=settings.overlap)
    preparation_ms = (perf_counter()-start)*1000
    preliminary = search.trials[-1]
    observations, sources = [], []
    model_calls = reused = 0
    start = perf_counter()
    for tile in plan.tiles:
        canvas = np.asarray(tile.image)
        old_fields = preliminary.observation.full_fields
        can_reuse = (settings.reuse_preliminary and old_fields is not None
                     and old_fields.shape == (CHANNEL_COUNT, canvas.shape[0], canvas.shape[1])
                     and np.array_equal(canvas, np.asarray(preliminary.prepared.image)))
        if can_reuse:
            fields = old_fields
            input_array = preliminary.observation.input_array
            representation = preliminary.observation.input_representation
            reused += 1
            sources.append('preliminary')
        else:
            prediction = predict(canvas)
            fields, input_array = prediction if isinstance(prediction, tuple) else (prediction, None)
            representation = input_representation
            model_calls += 1
            sources.append('inferred')
        observations.append(observation_from_prepared(tile, fields, input_array=input_array,
                                                       input_representation=representation))
    observation_ms = (perf_counter()-start)*1000
    start = perf_counter()
    width, height = plan.transform.resized_size
    result = recognize_global(observations, (height, width), global_settings)
    global_ms = (perf_counter()-start)*1000
    candidate = _screen_geometry(result.geometry, plan.transform, crop)
    accepted = candidate if result.accepted else None
    lattice = _screen_lattice(result.lattice, plan.transform, crop)
    status = ('accepted' if result.accepted else 'no_final_lattice' if result.lattice is None
              else 'rejected')
    physical_sides = (_screen_physical_sides(result.boundaries, plan.transform, crop)
                      if result.strategy == "joint_boundary" else {})
    return AdaptiveResult(status, search, search.selected_scale, crop, (px, py), plan,
                          tuple(observations), tuple(sources), model_calls, reused, result,
                          candidate, accepted, lattice, result.reasons, search_ms, preparation_ms,
                          observation_ms, global_ms, physical_sides)
