"""Validated policy for board sampling."""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math

from synthetic_scenes.sampling.constants import board as defaults
from synthetic_scenes.sampling.utils import validate_weights
from synthetic_scenes.sampling.policies.utils import _number, _range

def eligible_bands(distribution, minimum, cap):
    """Filter whole bands before weighting, excluding disabled choices."""
    return {(lo, hi): weight for (lo, hi), weight in distribution.items()
            if weight > 0 and lo >= minimum and hi <= cap}


@dataclass(frozen=True)
class BoardPolicy:
    board_count_weights: dict = field(default_factory=lambda: dict(defaults.BOARD_COUNT_WEIGHTS))
    min_board_dimension: int = defaults.MIN_BOARD_DIMENSION
    max_board_dimension_by_count: dict = field(default_factory=lambda: dict(defaults.MAX_BOARD_DIMENSION_BY_COUNT))
    board_size_weights: dict = field(default_factory=lambda: dict(defaults.BOARD_SIZE_WEIGHTS))
    board_dimension_distribution: dict = field(default_factory=lambda: deepcopy(defaults.BOARD_DIMENSION_DISTRIBUTION))
    aspect_ratio_weights: dict = field(default_factory=lambda: dict(defaults.ASPECT_RATIO_WEIGHTS))
    portrait_probability: float = defaults.PORTRAIT_PROBABILITY
    mine_density_range: tuple = defaults.MINE_DENSITY_RANGE
    use_standard_mine_counts: bool = True
    target_pitch: bool = False
    # Rendered cell body in pixels before capture transformations.
    min_native_cell_size: int = defaults.MIN_NATIVE_CELL_SIZE
    min_target_pitch: float = defaults.SAFE_MIN_TARGET_PITCH
    native_cell_size_distribution: dict = field(default_factory=lambda: dict(defaults.NATIVE_CELL_SIZE_DISTRIBUTION))
    target_pitch_distribution: dict = field(default_factory=lambda: dict(defaults.TARGET_PITCH_DISTRIBUTION))
    resolution_caps: dict = field(default_factory=lambda: dict(defaults.RESOLUTION_CAPS))
    min_effective_cell_size: float | None = defaults.MIN_EFFECTIVE_CELL_SIZE

    @classmethod
    def safe(cls, **kwargs):
        return cls(min_target_pitch=defaults.SAFE_MIN_TARGET_PITCH, **kwargs)

    @classmethod
    def extended(cls, **kwargs):
        return cls(min_target_pitch=defaults.EXTENDED_MIN_TARGET_PITCH, **kwargs)

    def __post_init__(self):
        if type(self.target_pitch) is not bool:
            raise ValueError("target_pitch must be a boolean")
        value = self.min_effective_cell_size
        if value is not None:
            try:
                valid = type(value) in (int, float) and math.isfinite(value) and value > 0
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError("min_effective_cell_size must be finite and positive or None")
        for name in ("board_count_weights", "max_board_dimension_by_count", "board_size_weights", "aspect_ratio_weights", "board_dimension_distribution"):
            object.__setattr__(self, name, deepcopy(getattr(self, name)))
        validate_weights(self.board_count_weights, set(defaults.BOARD_COUNT_WEIGHTS), "board_count_weights")
        if any(type(k) is not int for k in self.board_count_weights):
            raise ValueError("Invalid board count")
        if type(self.min_board_dimension) is not int or self.min_board_dimension < 1:
            raise ValueError("Invalid minimum dimension")
        if set(self.max_board_dimension_by_count) != set(defaults.MAX_BOARD_DIMENSION_BY_COUNT) or any(type(k) is not int or type(v) is not int or v < self.min_board_dimension for k, v in self.max_board_dimension_by_count.items()):
            raise ValueError("Invalid maximum dimensions")
        validate_weights(self.board_size_weights, set(defaults.BOARD_SIZE_WEIGHTS), "board_size_weights")
        for band in self.aspect_ratio_weights:
            if not isinstance(band, tuple) or len(band) != 2 or any(type(x) not in (int, float) or not math.isfinite(x) for x in band) or not 1 <= band[0] <= band[1]:
                raise ValueError("Invalid aspect ratio band")
        validate_weights(self.aspect_ratio_weights, set(self.aspect_ratio_weights), "aspect_ratio_weights")
        _number(self.portrait_probability, "portrait_probability", 0, 1)
        if type(self.use_standard_mine_counts) is not bool:
            raise ValueError("use_standard_mine_counts must be a boolean")
        density = _range(self.mine_density_range, "mine_density_range", 1)
        if not 0 < density[0] <= density[1] < 1:
            raise ValueError("Invalid mine density")
        object.__setattr__(self, "mine_density_range", density)
        if not isinstance(self.board_dimension_distribution, dict):
            raise ValueError("Invalid board dimension distribution")
        dimension_weights = {}
        dimension_ranges = []
        for name, item in self.board_dimension_distribution.items():
            if not isinstance(name, str) or not isinstance(item, dict) or set(item) != {"weight", "range"}:
                raise ValueError("Invalid board dimension distribution")
            bounds = item["range"]
            if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                    or any(type(value) is not int or value < 1 for value in bounds)
                    or bounds[0] > bounds[1]):
                raise ValueError("Invalid board dimension range")
            item["range"] = tuple(bounds)
            dimension_ranges.append(item["range"])
            dimension_weights[name] = item["weight"]
        validate_weights(dimension_weights, set(dimension_weights), "board_dimension_distribution")
        dimension_ranges.sort()
        if any(first[1] >= second[0] for first, second in zip(dimension_ranges, dimension_ranges[1:])):
            raise ValueError("Board dimension ranges must not overlap")

        self._validate_resolution()

    def _validate_resolution(self):
        if type(self.min_native_cell_size) is not int or self.min_native_cell_size < 1:
            raise ValueError("Invalid min_native_cell_size")
        pitch = self.min_target_pitch
        if type(pitch) not in (int, float) or not 0 < pitch < math.inf:
            raise ValueError("Invalid min_target_pitch")
        caps = self.resolution_caps
        if not isinstance(caps, dict) or caps.keys() != self.board_dimension_distribution.keys():
            raise ValueError("Resolution caps must match board dimension categories")
        if any(type(cap) is not int or cap < 1 for cap in caps.values()):
            raise ValueError("Invalid resolution cap")
        object.__setattr__(self, "resolution_caps", dict(caps))
        for name, minimum in (("native_cell_size_distribution", self.min_native_cell_size),
                              ("target_pitch_distribution", pitch)):
            weights = getattr(self, name)
            if not isinstance(weights, dict):
                raise ValueError(f"Invalid {name}")
            validate_weights(weights, set(weights), name)
            if any(not isinstance(band, tuple) or len(band) != 2
                   or any(type(x) is not int or x < 1 for x in band) or band[0] >= band[1]
                   for band in weights):
                raise ValueError(f"Invalid {name} bands")
            bands = sorted(weights)
            if any(a[1] > b[0] for a, b in zip(bands, bands[1:])):
                raise ValueError(f"Overlapping {name} bands")
            for cap in caps.values():
                if not eligible_bands(weights, minimum, cap):
                    raise ValueError(f"No eligible positive-weight {name} band for cap {cap}")
            object.__setattr__(self, name, dict(weights))

    def to_dict(self):
        data = asdict(self)
        for name in ("board_count_weights", "max_board_dimension_by_count", "aspect_ratio_weights",
                     "native_cell_size_distribution", "target_pitch_distribution"):
            data[name] = [[list(k) if isinstance(k, tuple) else k, v] for k, v in data[name].items()]
        return data

    @classmethod
    def from_dict(cls, data):
        data = deepcopy(data)
        for name in ("board_dimension_distribution", "min_effective_cell_size", "use_standard_mine_counts",
                     "target_pitch", "min_native_cell_size", "min_target_pitch", "resolution_caps",
                     "native_cell_size_distribution", "target_pitch_distribution"):
            if name not in data:
                raise ValueError(f"Incomplete board policy: missing {name}")
        if "resolution" in data:
            raise ValueError("Invalid resolution policy")
        for name in ("board_count_weights", "max_board_dimension_by_count", "aspect_ratio_weights",
                     "native_cell_size_distribution", "target_pitch_distribution"):
            entries = data[name]
            data[name] = {(tuple(k) if isinstance(k, list) else k): v for k, v in entries}
            if len(data[name]) != len(entries):
                raise ValueError(f"Duplicate {name} choice")
        return cls(**data)
