"""Appearance surface sampling policy."""
from dataclasses import dataclass, field

from synthetic_scenes.sampling_next.constants.appearance import surface
from synthetic_scenes.sampling_next.policies.utils import _number, _range
from synthetic_scenes.sampling_next.utils import validate_weights
from synthetic_scenes.schema import GameAppearance


@dataclass(frozen=True)
class SurfacePolicy:
    classic_bevel_variation_probability: float = surface.CLASSIC_BEVEL_VARIATION_PROBABILITY
    classic_bevel_ratio_range: tuple[float, float] = surface.CLASSIC_BEVEL_RATIO_RANGE
    classic_border_variation_probability: float = surface.CLASSIC_BORDER_VARIATION_PROBABILITY
    classic_border_ratio_range: tuple[float, float] = surface.CLASSIC_BORDER_RATIO_RANGE
    classic_revealed_border_weights: dict[str, float] = field(default_factory=lambda: dict(surface.CLASSIC_REVEALED_BORDER_WEIGHTS))
    windows7_covered_shadow_probability: float = surface.WINDOWS7_COVERED_SHADOW_PROBABILITY
    windows7_lighting_style_weights: dict[str, float] = field(default_factory=lambda: dict(surface.WINDOWS7_LIGHTING_STYLE_WEIGHTS))
    microsoft_gap_variation_probability: float = surface.MICROSOFT_GAP_VARIATION_PROBABILITY
    microsoft_gap_ratio_range: tuple[float, float] = surface.MICROSOFT_GAP_RATIO_RANGE
    microsoft_elevation_probability: float = surface.MICROSOFT_ELEVATION_PROBABILITY
    microsoft_elevation_variation_probability: float = surface.MICROSOFT_ELEVATION_VARIATION_PROBABILITY
    microsoft_elevation_ratio_range: tuple[float, float] = surface.MICROSOFT_ELEVATION_RATIO_RANGE
    google_boundary_mode_weights: dict[str, float] = field(default_factory=lambda: dict(surface.GOOGLE_BOUNDARY_MODE_WEIGHTS))
    google_boundary_variation_probability: float = surface.GOOGLE_BOUNDARY_VARIATION_PROBABILITY
    google_boundary_ratio_range: tuple[float, float] = surface.GOOGLE_BOUNDARY_RATIO_RANGE
    flat_border_variation_probability: float = surface.FLAT_BORDER_VARIATION_PROBABILITY
    flat_border_ratio_range: tuple[float, float] = surface.FLAT_BORDER_RATIO_RANGE
    rounded_gap_variation_probability: float = surface.ROUNDED_GAP_VARIATION_PROBABILITY
    rounded_gap_ratio_range: tuple[float, float] = surface.ROUNDED_GAP_RATIO_RANGE
    rounded_radius_variation_probability: float = surface.ROUNDED_RADIUS_VARIATION_PROBABILITY
    rounded_radius_ratio_range: tuple[float, float] = surface.ROUNDED_RADIUS_RATIO_RANGE

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if name.endswith("_probability"):
                _number(value, name, 0, 1)
            elif name.endswith("_weights"):
                allowed = getattr(surface, name.upper())
                validate_weights(value, set(allowed), name)
                object.__setattr__(self, name, dict(value))
            else:
                value = _range(value, name, 1)
                field_name = "boundary_ratio" if name == "google_boundary_ratio_range" else name.removesuffix("_range")
                for endpoint in value:
                    GameAppearance.model_validate({field_name: endpoint})
                object.__setattr__(self, name, value)
