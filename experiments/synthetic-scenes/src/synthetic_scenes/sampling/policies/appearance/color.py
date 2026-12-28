"""Appearance color sampling policy."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
import math

from synthetic_scenes.color.palette import SearchBudget
from synthetic_scenes.sampling.constants.appearance import color
from synthetic_scenes.sampling.policies.utils import _number, _range
from synthetic_scenes.sampling.utils import validate_weights


@dataclass(frozen=True)
class ColorPolicy:
    color_mode_weights: dict[str, float] = field(default_factory=lambda: dict(color.COLOR_MODE_WEIGHTS))
    surface_lightness_ranges: dict[str, tuple[float, float]] = field(default_factory=lambda: deepcopy(color.SURFACE_LIGHTNESS_RANGES))
    surface_colorfulness_distribution: dict = field(default_factory=lambda: deepcopy(color.SURFACE_COLORFULNESS_DISTRIBUTION))
    foreground_lightness_range: tuple[float, float] = color.EXTENDED_FOREGROUND_RANGES["lightness"]
    foreground_chroma_range: tuple[float, float] = color.EXTENDED_FOREGROUND_RANGES["chroma"]
    hue_range: tuple[float, float] = color.EXTENDED_FOREGROUND_RANGES["hue"]
    min_background_surface_contrast: float = color.MIN_BACKGROUND_SURFACE_CONTRAST
    min_surface_contrast: float = color.MIN_SURFACE_CONTRAST
    min_foreground_contrast: float = color.EXTENDED_MIN_FOREGROUND_CONTRAST
    min_background_revealed_contrast: float | None = color.MIN_BACKGROUND_REVEALED_CONTRAST
    min_digit_distance: float | None = None
    budget: SearchBudget | None = None

    gamut_aware: bool = True
    foreground_ranges: dict[str, dict] = field(default_factory=dict)

    @classmethod
    def safe(cls):
        return cls(
            foreground_ranges=color.SAFE_FOREGROUND_RANGES,
            min_foreground_contrast=color.SAFE_MIN_FOREGROUND_CONTRAST,
        )

    @classmethod
    def extended(cls):
        return cls()

    def __post_init__(self):
        if type(self.gamut_aware) is not bool:
            raise ValueError("gamut_aware must be a boolean")
        validate_weights(self.color_mode_weights, set(color.COLOR_MODE_WEIGHTS), "color_mode_weights")
        object.__setattr__(self, "color_mode_weights", dict(self.color_mode_weights))
        if not isinstance(self.surface_lightness_ranges, Mapping) or set(self.surface_lightness_ranges) != {"light", "dark"}:
            raise ValueError("Surface lightness ranges require light and dark")
        object.__setattr__(self, "surface_lightness_ranges", {k: _range(v, k, 1) for k, v in self.surface_lightness_ranges.items()})
        distribution = self.surface_colorfulness_distribution
        if not isinstance(distribution, Mapping) or not distribution or any(not isinstance(k, str) or not k for k in distribution):
            raise ValueError("Invalid colorfulness distribution")
        ordered = [k for k in color.SURFACE_COLORFULNESS_DISTRIBUTION if k in distribution]
        ordered += sorted(set(distribution) - set(ordered))
        distribution = {k: deepcopy(distribution[k]) for k in ordered}
        for name, item in distribution.items():
            if (not isinstance(item, Mapping) or set(item) not in (
                    {"weight", "max_chroma"}, {"weight", "relative_chroma"})
                    or type(item["weight"]) is not int or item["weight"] < 0):
                raise ValueError(f"Invalid colorfulness: {name}")
            if "relative_chroma" in item:
                if self.gamut_aware is False:
                    raise ValueError("Relative chroma requires gamut-aware sampling")
                item["relative_chroma"] = _range(item["relative_chroma"], name, 1)
            else:
                if not isinstance(item["max_chroma"], Mapping) or set(item["max_chroma"]) != {"light", "dark"}:
                    raise ValueError(f"Invalid chroma modes: {name}")
                for value in item["max_chroma"].values():
                    _number(value, name, 0, math.inf)
        if not sum(item["weight"] for item in distribution.values()):
            raise ValueError("Colorfulness weights must have a positive total")
        object.__setattr__(self, "surface_colorfulness_distribution", distribution)
        object.__setattr__(self, "foreground_lightness_range", _range(self.foreground_lightness_range, "foreground_lightness", 1))
        object.__setattr__(self, "foreground_chroma_range", _range(self.foreground_chroma_range, "foreground_chroma", math.inf))
        object.__setattr__(self, "hue_range", _range(self.hue_range, "hue", 360, ordered=False))
        for name in ("min_background_surface_contrast", "min_surface_contrast", "min_foreground_contrast", "min_background_revealed_contrast"):
            value = getattr(self, name)
            if value is not None or name != "min_background_revealed_contrast":
                _number(value, name, 1, 21)
        if not isinstance(self.foreground_ranges, Mapping) or not self.foreground_ranges.keys() <= color.SAFE_FOREGROUND_RANGES.keys():
            raise ValueError("Invalid foreground roles")
        ranges = {}
        for role, bounds in self.foreground_ranges.items():
            if not isinstance(bounds, Mapping) or set(bounds) != {"lightness", "chroma", "hue"}:
                raise ValueError(f"Invalid foreground ranges: {role}")
            ranges[role] = {
                "lightness": _range(bounds["lightness"], role, 1),
                "chroma": _range(bounds["chroma"], role, math.inf),
                "hue": _range(bounds["hue"], role, 360, ordered=False),
            }
        object.__setattr__(self, "foreground_ranges", ranges)
        if self.min_digit_distance is not None:
            _number(self.min_digit_distance, "min_digit_distance", 0, math.inf)
        if self.budget is None:
            object.__setattr__(self, "budget", SearchBudget(
                candidate_pool_size=64, candidate_batch_size=96,
                generation_attempts=4096, search_steps=500, pool_retries=3))
        if isinstance(self.budget, Mapping):
            object.__setattr__(self, "budget", SearchBudget(**self.budget))
        if not isinstance(self.budget, SearchBudget):
            raise ValueError("Invalid search budget")
        for name in ("candidate_pool_size", "candidate_batch_size", "generation_attempts", "search_steps"):
            if type(getattr(self.budget, name)) is not int or getattr(self.budget, name) < 1:
                raise ValueError(f"Invalid budget: {name}")
        if type(self.budget.pool_retries) is not int or self.budget.pool_retries < 0:
            raise ValueError("Invalid budget: pool_retries")
