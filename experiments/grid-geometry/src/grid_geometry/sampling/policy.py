"""Validated, serializable policy for geometry observation sampling."""
from copy import deepcopy
from dataclasses import dataclass, field
import math

from synthetic_scenes.sampling.utils import validate_weights

from . import constants as defaults


def _number(value, name, low, high=None):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < low or (high is not None and value > high)):
        raise ValueError(f"invalid {name}")


@dataclass(frozen=True)
class ObservationPolicy:
    negative_probability: float = defaults.NEGATIVE_PROBABILITY
    boundary_probability: float = defaults.BOUNDARY_PROBABILITY
    source_mode_weights: dict = field(default_factory=lambda: deepcopy(defaults.SOURCE_MODE_WEIGHTS))
    pitch_distribution: dict = field(default_factory=lambda: dict(defaults.PITCH_DISTRIBUTION))
    boundary_position_range: tuple = defaults.BOUNDARY_POSITION_RANGE
    min_interior_periods: float = defaults.MIN_INTERIOR_PERIODS
    min_exterior_periods: float = defaults.MIN_EXTERIOR_PERIODS
    min_free_axis_fraction: float = defaults.MIN_FREE_AXIS_FRACTION
    negative_objective_weights: dict = field(default_factory=lambda: dict(defaults.NEGATIVE_OBJECTIVE_WEIGHTS))
    hard_negative_applications: tuple = defaults.HARD_NEGATIVE_APPLICATIONS
    hard_negative_min_overlap_ratio: float = defaults.HARD_NEGATIVE_MIN_OVERLAP_RATIO

    def __post_init__(self):
        for name in ("source_mode_weights", "pitch_distribution", "negative_objective_weights"):
            object.__setattr__(self, name, deepcopy(getattr(self, name)))
        for name in ("negative_probability", "boundary_probability", "min_free_axis_fraction",
                     "hard_negative_min_overlap_ratio"):
            _number(getattr(self, name), name, 0, 1)
        for name in ("min_interior_periods", "min_exterior_periods"):
            _number(getattr(self, name), name, 0)
            if getattr(self, name) == 0:
                raise ValueError(f"{name} must be positive")
        bounds = self.boundary_position_range
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError("invalid boundary_position_range")
        for value in bounds:
            _number(value, "boundary_position_range", 0, 1)
        if bounds[0] > bounds[1]:
            raise ValueError("invalid boundary_position_range")
        object.__setattr__(self, "boundary_position_range", tuple(bounds))
        if not isinstance(self.source_mode_weights, dict) or set(self.source_mode_weights) != {"boundary", "interior", "negative"}:
            raise ValueError("invalid source_mode_weights objectives")
        for objective, weights in self.source_mode_weights.items():
            validate_weights(weights, {"desktop", "game", "grid"}, f"{objective} source modes")
        if any(self.source_mode_weights["negative"].get(mode, 0) for mode in ("game", "grid")):
            raise ValueError("negative sources must be desktop scenes")
        validate_weights(self.negative_objective_weights, {"ordinary", "hard"}, "negative objectives")
        apps = self.hard_negative_applications
        if (not isinstance(apps, (tuple, list)) or not apps
                or any(not isinstance(app, str) for app in apps)
                or len(set(apps)) != len(apps)
                or not set(apps) <= set(defaults.HARD_NEGATIVE_APPLICATIONS)):
            raise ValueError("invalid hard_negative_applications")
        object.__setattr__(self, "hard_negative_applications", tuple(apps))
        if not isinstance(self.pitch_distribution, dict):
            raise ValueError("invalid pitch_distribution")
        for band in self.pitch_distribution:
            if not isinstance(band, tuple) or len(band) != 2:
                raise ValueError("invalid pitch band")
            for value in band:
                _number(value, "pitch band", 0)
            if band[0] <= 0 or band[0] >= band[1]:
                raise ValueError("invalid pitch band")
        validate_weights(self.pitch_distribution, set(self.pitch_distribution), "pitch_distribution")
        bands = sorted(self.pitch_distribution)
        if any(a[1] > b[0] for a, b in zip(bands, bands[1:])):
            raise ValueError("pitch bands must not overlap")

    def to_dict(self):
        return {
            "negative_probability": self.negative_probability,
            "boundary_probability": self.boundary_probability,
            "source_mode_weights": deepcopy(self.source_mode_weights),
            "pitch_distribution": [[list(band), weight] for band, weight in self.pitch_distribution.items()],
            "boundary_position_range": list(self.boundary_position_range),
            "min_interior_periods": self.min_interior_periods,
            "min_exterior_periods": self.min_exterior_periods,
            "min_free_axis_fraction": self.min_free_axis_fraction,
            "negative_objective_weights": deepcopy(self.negative_objective_weights),
            "hard_negative_applications": list(self.hard_negative_applications),
            "hard_negative_min_overlap_ratio": self.hard_negative_min_overlap_ratio,
        }

    @classmethod
    def from_dict(cls, data):
        values = deepcopy(data)
        entries = values["pitch_distribution"]
        if not isinstance(entries, list):
            raise ValueError("invalid pitch_distribution")
        try:
            bands = [(tuple(band), weight) for band, weight in entries]
            if len(dict(bands)) != len(bands):
                raise ValueError("duplicate pitch band")
            values["pitch_distribution"] = dict(bands)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid pitch_distribution") from exc
        return cls(**values)
