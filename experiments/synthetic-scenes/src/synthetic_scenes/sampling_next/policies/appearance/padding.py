"""Region padding sampling policy."""
from dataclasses import dataclass

from synthetic_scenes.minesweeper.geometry import validate_region_padding_scale
from synthetic_scenes.sampling_next.constants.appearance import padding
from synthetic_scenes.sampling_next.policies.utils import _number


@dataclass(frozen=True)
class PaddingPolicy:
    padding_variation_probability: float = padding.PADDING_VARIATION_PROBABILITY
    region_padding_scale_range: tuple[float, float] = padding.PADDING_SCALE_RANGE

    def __post_init__(self):
        _number(self.padding_variation_probability, "padding_variation_probability", 0, 1)
        bounds = self.region_padding_scale_range
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError("Invalid region_padding_scale_range")
        for endpoint in bounds:
            validate_region_padding_scale(endpoint)
        if bounds[0] > bounds[1]:
            raise ValueError("Invalid region_padding_scale_range")
        object.__setattr__(self, "region_padding_scale_range", tuple(bounds))
