"""Validated policy for board sampling."""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math

from synthetic_scenes.sampling.constants import board as defaults
from synthetic_scenes.sampling.utils import validate_weights
from synthetic_scenes.sampling.policies.utils import _number, _range

_DEFAULT_CONDITIONAL = object()


class _DefaultCellSizeBands(list):
    """Identify inherited defaults when dataclasses.replace changes the distribution."""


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
    cell_size_distribution: dict = field(default_factory=lambda: deepcopy(defaults.CELL_SIZE_DISTRIBUTION))
    cell_size_weights_by_longest_dimension: object = _DEFAULT_CONDITIONAL
    min_effective_cell_size: float | None = defaults.MIN_EFFECTIVE_CELL_SIZE

    def __post_init__(self):
        value = self.min_effective_cell_size
        if value is not None:
            try:
                valid = type(value) in (int, float) and math.isfinite(value) and value > 0
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError("min_effective_cell_size must be finite and positive or None")
        for name in ("board_count_weights", "max_board_dimension_by_count", "board_size_weights", "aspect_ratio_weights", "board_dimension_distribution", "cell_size_distribution"):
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
        weights = {}
        for name, item in self.cell_size_distribution.items():
            if not isinstance(name, str) or not isinstance(item, dict) or set(item) != {"weight", "range"}:
                raise ValueError("Invalid cell size distribution")
            bounds = item["range"]
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or any(type(x) is not int or x < 8 for x in bounds) or bounds[0] > bounds[1]:
                raise ValueError("Invalid cell size range")
            item["range"] = tuple(bounds)
            weights[name] = item["weight"]
        validate_weights(weights, set(weights), "cell_size_distribution")
        conditional = self.cell_size_weights_by_longest_dimension
        if conditional is _DEFAULT_CONDITIONAL:
            conditional = (_DefaultCellSizeBands(deepcopy(defaults.CELL_SIZE_WEIGHTS_BY_LONGEST_DIMENSION))
                           if self.cell_size_distribution == defaults.CELL_SIZE_DISTRIBUTION else None)
            if conditional is not None:
                first, last = conditional[0], conditional[-1]
                first["range"] = (min(first["range"][0], self.min_board_dimension), first["range"][1])
                last["range"] = (last["range"][0], max(last["range"][1], max(self.max_board_dimension_by_count.values())))
        elif (isinstance(conditional, _DefaultCellSizeBands)
              and self.cell_size_distribution != defaults.CELL_SIZE_DISTRIBUTION):
            # dataclasses.replace carries the old default when replacing the distribution.
            conditional = None
        if conditional is not None:
            conditional = deepcopy(conditional)
            if not isinstance(conditional, (list, tuple)) or not conditional:
                raise ValueError("Invalid conditional cell size weights")
            previous = None
            for band in conditional:
                if not isinstance(band, dict) or set(band) != {"range", "weights"}:
                    raise ValueError("Invalid conditional cell size band")
                bounds = band["range"]
                if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                        or any(type(value) is not int for value in bounds)):
                    raise ValueError("Invalid conditional cell size range")
                if ((previous is None and bounds[0] > self.min_board_dimension)
                        or (previous is not None and bounds[0] != previous + 1)
                        or bounds[0] < 1 or bounds[1] < bounds[0]):
                    raise ValueError("Conditional cell size ranges must cover dimensions without gaps")
                band["range"] = tuple(bounds)
                if set(band["weights"]) != set(weights):
                    raise ValueError("Conditional cell size categories must match the distribution")
                validate_weights(band["weights"], set(weights), "conditional cell size")
                previous = bounds[1]
            if previous < max(self.max_board_dimension_by_count.values()):
                raise ValueError("Conditional cell size ranges do not cover maximum dimensions")
        object.__setattr__(self, "cell_size_weights_by_longest_dimension", conditional)

    def to_dict(self):
        data = asdict(self)
        if not getattr(self, "_serialize_min_effective_cell_size", True) and self.min_effective_cell_size is None:
            data.pop("min_effective_cell_size")
        if data["cell_size_weights_by_longest_dimension"] is None:
            data.pop("cell_size_weights_by_longest_dimension")
        else:
            data["cell_size_weights_by_longest_dimension"] = list(data["cell_size_weights_by_longest_dimension"])
        if not getattr(self, "_serialize_use_standard_mine_counts", True):
            data.pop("use_standard_mine_counts")
        for name in ("board_count_weights", "max_board_dimension_by_count", "aspect_ratio_weights"):
            data[name] = [[list(k) if isinstance(k, tuple) else k, v] for k, v in data[name].items()]
        return data

    @classmethod
    def from_dict(cls, data):
        data = deepcopy(data)
        historical_minimum = "min_effective_cell_size" not in data
        if historical_minimum:
            data["min_effective_cell_size"] = None
        if "board_dimension_distribution" not in data:
            raise ValueError("Historical board policy lacks board_dimension_distribution; generation replay is unsupported")
        if "cell_size_weights_by_longest_dimension" not in data:
            data["cell_size_weights_by_longest_dimension"] = None
        for name in ("board_count_weights", "max_board_dimension_by_count", "aspect_ratio_weights"):
            data[name] = {(tuple(k) if isinstance(k, list) else k): v for k, v in data[name]}
        policy = cls(**data)
        if historical_minimum:
            object.__setattr__(policy, "_serialize_min_effective_cell_size", False)
        if "use_standard_mine_counts" not in data:
            object.__setattr__(policy, "_serialize_use_standard_mine_counts", False)
        return policy
