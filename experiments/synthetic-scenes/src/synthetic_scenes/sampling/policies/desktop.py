"""Desktop sampling policy with explicit conditional distributions."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field

from synthetic_scenes.minesweeper.geometry import validate_zoom
from synthetic_scenes.sampling.constants import desktop as d
from synthetic_scenes.sampling.policies.utils import _number, _range
from synthetic_scenes.sampling.utils import validate_weights


def _default(value):
    return field(default_factory=lambda: deepcopy(value))


@dataclass(frozen=True)
class DesktopPolicy:
    resolution_category_weights: dict = _default(d.RESOLUTION_CATEGORY_WEIGHTS)
    resolution_options: dict = _default(d.RESOLUTION_OPTIONS)
    display_scale_weights_by_category: dict = _default(d.DISPLAY_SCALE_WEIGHTS_BY_CATEGORY)
    shell_weights: dict = _default(d.SHELL_WEIGHTS)
    shell_style_weights_by_shell: dict = _default(d.SHELL_STYLE_WEIGHTS_BY_SHELL)
    color_scheme_weights_by_style: dict = _default(d.COLOR_SCHEME_WEIGHTS_BY_STYLE)
    component_visibility_probabilities: dict = _default(d.COMPONENT_VISIBILITY_PROBABILITIES)
    dock_height_weights: dict = _default(d.DOCK_HEIGHT_WEIGHTS)
    dock_height_ranges: dict = _default(d.DOCK_HEIGHT_RANGES)
    custom_accent_weights_by_style: dict = _default(d.CUSTOM_ACCENT_WEIGHTS_BY_STYLE)
    accent_saturation_range: tuple = d.ACCENT_SATURATION_RANGE
    accent_lightness_range: tuple = d.ACCENT_LIGHTNESS_RANGE
    wallpaper_type_weights: dict = _default(d.WALLPAPER_TYPE_WEIGHTS)
    wallpaper_placement_weights: dict = _default(d.WALLPAPER_PLACEMENT_WEIGHTS)
    cleanliness_weights: dict = _default(d.CLEANLINESS_WEIGHTS)
    extra_window_count_weights_by_cleanliness: dict = _default(d.EXTRA_WINDOW_COUNT_WEIGHTS_BY_CLEANLINESS)
    application_type_weights: dict = _default(d.APPLICATION_TYPE_WEIGHTS)

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            object.__setattr__(self, name, deepcopy(getattr(self, name)))
        for name, allowed in (("shell_weights", d.SHELL_WEIGHTS), ("dock_height_weights", d.DOCK_HEIGHT_WEIGHTS), ("wallpaper_type_weights", d.WALLPAPER_TYPE_WEIGHTS), ("wallpaper_placement_weights", d.WALLPAPER_PLACEMENT_WEIGHTS), ("cleanliness_weights", d.CLEANLINESS_WEIGHTS), ("application_type_weights", d.APPLICATION_TYPE_WEIGHTS)):
            validate_weights(getattr(self, name), set(allowed), name)
        for name, defaults, allowed in (("shell_style_weights_by_shell", d.SHELL_STYLE_WEIGHTS_BY_SHELL, {"modern", "classic"}), ("color_scheme_weights_by_style", d.COLOR_SCHEME_WEIGHTS_BY_STYLE, None), ("custom_accent_weights_by_style", d.CUSTOM_ACCENT_WEIGHTS_BY_STYLE, {True, False}), ("extra_window_count_weights_by_cleanliness", d.EXTRA_WINDOW_COUNT_WEIGHTS_BY_CLEANLINESS, None)):
            groups = getattr(self, name)
            if set(groups) != set(defaults):
                raise ValueError(f"Invalid {name} groups")
            for group, weights in groups.items():
                validate_weights(weights, allowed if allowed is not None else (set(defaults[group]) if name == "color_scheme_weights_by_style" else set(weights)), name)
                for key in weights:
                    if name == "custom_accent_weights_by_style" and type(key) is not bool:
                        raise ValueError("Invalid accent choice")
                    if name == "extra_window_count_weights_by_cleanliness" and (type(key) is not int or key < 0):
                        raise ValueError("Invalid application count")
        if not isinstance(self.resolution_options, Mapping) or not isinstance(self.display_scale_weights_by_category, Mapping):
            raise ValueError("Invalid resolution categories")
        categories = set(self.resolution_options)
        if (not categories or any(not isinstance(category, str) or not category for category in categories)
                or set(self.display_scale_weights_by_category) != categories):
            raise ValueError("Invalid resolution categories")
        validate_weights(self.resolution_category_weights, categories, "resolution_category_weights")
        for category, options in self.resolution_options.items():
            if not isinstance(options, (list, tuple)) or not options or any(
                not isinstance(pair, (tuple, list)) or len(pair) != 2
                or any(type(value) is not int for value in pair)
                or pair[0] < 320 or pair[1] < 240 for pair in options
            ):
                raise ValueError("Invalid resolution")
            self.resolution_options[category] = tuple(tuple(pair) for pair in options)
        for weights in self.display_scale_weights_by_category.values():
            if not isinstance(weights, Mapping):
                raise ValueError("Invalid display scale distribution")
            validate_weights(weights, set(weights), "display_scale_weights_by_category")
            for scale in weights:
                validate_zoom(scale)
        if set(self.component_visibility_probabilities) != set(d.COMPONENT_VISIBILITY_PROBABILITIES):
            raise ValueError("Invalid visibility components")
        for value in self.component_visibility_probabilities.values():
            _number(value, "visibility", 0, 1)
        if set(self.dock_height_ranges) != set(d.DOCK_HEIGHT_RANGES):
            raise ValueError("Invalid dock height groups")
        for name, bounds in self.dock_height_ranges.items():
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or any(type(x) is not int or not 32 <= x <= 120 for x in bounds) or bounds[0] > bounds[1]:
                raise ValueError("Invalid dock height range")
            self.dock_height_ranges[name] = tuple(bounds)
        for name in ("accent_saturation_range", "accent_lightness_range"):
            object.__setattr__(self, name, _range(getattr(self, name), name, 1))

    def to_dict(self):
        data = asdict(self)
        for name in ("display_scale_weights_by_category", "custom_accent_weights_by_style", "extra_window_count_weights_by_cleanliness"):
            data[name] = {group: list(map(list, weights.items())) for group, weights in data[name].items()}
        return data

    @classmethod
    def from_dict(cls, data):
        data = deepcopy(data)
        for name in ("display_scale_weights_by_category", "custom_accent_weights_by_style", "extra_window_count_weights_by_cleanliness"):
            data[name] = {group: dict(weights) for group, weights in data[name].items()}
        return cls(**data)
