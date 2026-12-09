"""Bounded preliminary local lattice search in screenshot coordinates."""
from dataclasses import dataclass
import math
from numbers import Real
from time import perf_counter

from PIL import Image

from ..geometry import coordinate_array, validate_size
from ..preprocessing import DEFAULT_CANVAS_SIZE
from .observation_planning import prepare_observations, observation_from_prepared


@dataclass(frozen=True)
class SearchSettings:
    input_size: tuple[int, int] = DEFAULT_CANVAS_SIZE
    initial_scale: float = 1.0
    scale_multiplier: float = .5
    max_trials: int = 5
    post_coverage_trials: int = 1

    def __post_init__(self):
        object.__setattr__(self, 'input_size', validate_size(self.input_size, name='input size'))
        for value, name, upper_inclusive in ((self.initial_scale, 'initial scale', True),
                                              (self.scale_multiplier, 'scale multiplier', False)):
            if (not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value)
                    or value <= 0 or (value > 1 if upper_inclusive else value >= 1)):
                raise ValueError(f'invalid {name}')
        if type(self.max_trials) is not int or self.max_trials < 1:
            raise ValueError('max_trials must be a positive integer')
        if type(self.post_coverage_trials) is not int or self.post_coverage_trials < 0:
            raise ValueError('post_coverage_trials must be a nonnegative integer')


@dataclass(frozen=True)
class SourceLattice:
    """Periodic boundary origins and pitches; no complete-board extent implied."""
    origin_x: float
    origin_y: float
    pitch_x: float
    pitch_y: float


@dataclass(frozen=True)
class SearchTrial:
    index: int
    scale: float
    source_box: tuple[int, int, int, int]
    covers_domain: bool
    prepared: object
    observation: object
    inference_ms: float
    recognition_ms: float

    @property
    def actual_scale(self):
        t = self.prepared.crop_transform
        return t.scale_x, t.scale_y

    @property
    def scaled_size(self):
        return self.prepared.crop_transform.resized_size

    @property
    def known_box(self):
        return self.observation.known_box

    @property
    def decoder_status(self):
        return getattr(self.observation.decoding, 'status', None)

    @property
    def candidate_pitch(self):
        h = self.observation.hypothesis
        return None if h is None else (h.x.pitch, h.y.pitch)

    @property
    def source_pitch(self):
        pitch = self.candidate_pitch
        return None if pitch is None else tuple(float(v) for v in self.prepared.pitch_to_screen(pitch))

    @property
    def local_accepted(self):
        return self.observation.local_valid

    @property
    def reasons(self):
        return self.observation.reasons


@dataclass(frozen=True)
class SearchResult:
    domain: tuple[int, int, int, int]
    trials: tuple[SearchTrial, ...]
    termination: str
    selected_scale: float | None = None
    lattice: SourceLattice | None = None
    selected_trial_index: int | None = None

    @property
    def selected_trial(self):
        """The trial providing the selected lattice, including an earlier fallback."""
        if self.termination != "accepted":
            return None
        index = -1 if self.selected_trial_index is None else self.selected_trial_index
        return self.trials[index]


def _axis_window(lo, hi, center, limit):
    length = min(hi-lo, limit)
    start = min(max(math.floor(center - length/2), lo), hi-length)
    return start, start+length


def search_lattice(image, detection_box, padding, predict, settings=SearchSettings(), *,
                   input_representation=None, preferred_max_pitch=None):
    """Search one fixed-canvas observation per scale.

    ``predict`` receives an RGB uint8 HWC array and returns activated nine-channel
    fields, or (fields, actual input array), as in observe_tiles. Exceptions from
    inference and recognition propagate to the caller.

    With no preferred maximum, retain the first locally accepted scale as
    before. Otherwise continue downscaling accepted but oversized pitches.
    Stop at the first accepted scale with both pitches at or below the
    preferred maximum (smaller valid pitches need no further downscaling).
    If the search is exhausted, retain the latest accepted oversized trial.
    """
    import numpy as np
    if not isinstance(image, Image.Image) or image.mode != 'RGB':
        raise ValueError('image must be an RGB PIL image')
    values = coordinate_array(detection_box, name='detection box')
    if values.shape != (4,) or values[2] <= values[0] or values[3] <= values[1]:
        raise ValueError('invalid detection box')
    if not isinstance(padding, Real) or isinstance(padding, bool) or not math.isfinite(padding) or padding < 0:
        raise ValueError('padding must be finite and nonnegative')
    if not callable(predict) or not isinstance(settings, SearchSettings):
        raise ValueError('invalid prediction callable or settings')
    if preferred_max_pitch is not None and (
        not isinstance(preferred_max_pitch, Real)
        or isinstance(preferred_max_pitch, bool)
        or not math.isfinite(preferred_max_pitch)
        or preferred_max_pitch <= 0
    ):
        raise ValueError("preferred_max_pitch must be finite and positive")
    x0, y0, x1, y1 = (float(v) for v in values)
    domain = (math.floor(x0-padding), math.floor(y0-padding), math.ceil(x1+padding), math.ceil(y1+padding))
    center_x, center_y = (x0+x1)/2, (y0+y1)/2
    trials = []
    first_coverage = None
    fallback = None
    for index in range(settings.max_trials):
        scale = settings.initial_scale * settings.scale_multiplier**index
        if scale <= 0:
            raise ValueError('scale sequence underflow')
        # Floor guarantees rounding the resized dimension cannot exceed the canvas.
        limit_x = max(1, math.floor(settings.input_size[0]/scale))
        limit_y = max(1, math.floor(settings.input_size[1]/scale))
        left, right = _axis_window(domain[0], domain[2], center_x, limit_x)
        top, bottom = _axis_window(domain[1], domain[3], center_y, limit_y)
        box = (left, top, right, bottom)
        covered = box == domain
        if covered and first_coverage is None:
            first_coverage = index
        plan = prepare_observations(image, box, scale=scale, tile_size=settings.input_size)
        if plan.layout != (1, 1):
            raise RuntimeError('preliminary observation exceeded model input')
        tile = plan.tiles[0]
        start = perf_counter()
        prediction = predict(np.asarray(tile.image))
        inference_ms = (perf_counter()-start)*1000
        fields, input_array = prediction if isinstance(prediction, tuple) else (prediction, None)
        start = perf_counter()
        observation = observation_from_prepared(tile, fields, input_array=input_array, input_representation=input_representation)
        recognition_ms = (perf_counter()-start)*1000
        trial = SearchTrial(index, scale, box, covered, tile, observation, inference_ms, recognition_ms)
        trials.append(trial)
        if observation.local_valid and observation.hypothesis is not None:
            h = observation.hypothesis
            # Hypothesis origins are relative to the known rectangle, not canvas.
            ox, oy = observation.known_box[:2]
            origin = tile.input_to_screen((ox+h.x.origin, oy+h.y.origin))
            pitch = tile.pitch_to_screen((h.x.pitch, h.y.pitch))
            lattice = SourceLattice(float(origin[0]), float(origin[1]), float(pitch[0]), float(pitch[1]))
            if preferred_max_pitch is None or max(h.x.pitch, h.y.pitch) <= preferred_max_pitch:
                return SearchResult(domain, tuple(trials), "accepted", scale, lattice, index)
            fallback = (index, scale, lattice)
        if index + 1 == settings.max_trials:
            termination = "trial_limit"
            break
        if first_coverage is not None and index-first_coverage >= settings.post_coverage_trials:
            termination = "domain_coverage_limit"
            break
    if fallback is not None:
        index, scale, lattice = fallback
        return SearchResult(domain, tuple(trials), "accepted", scale, lattice, index)
    return SearchResult(domain, tuple(trials), termination)
