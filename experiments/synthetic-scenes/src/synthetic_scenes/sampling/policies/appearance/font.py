"""Font sampling policy."""
import math
from dataclasses import dataclass, field

from synthetic_scenes.sampling.constants.appearance import font
from synthetic_scenes.sampling.policies.utils import _number, _range
from synthetic_scenes.sampling.utils import validate_weights


@dataclass(frozen=True)
class FontPolicy:
    font_category_weights: dict[str, float] = field(default_factory=lambda: dict(font.EXTENDED_FONT_CATEGORY_WEIGHTS))
    font_bold_probability: float = font.FONT_BOLD_PROBABILITY
    font_scale_range: tuple[float, float] = font.FONT_SCALE_RANGE
    font_distortion_probability: float = font.EXTENDED_FONT_DISTORTION_PROBABILITY
    font_sx_range: tuple[float, float] = font.EXTENDED_FONT_SX_RANGE
    font_sy_range: tuple[float, float] = font.EXTENDED_FONT_SY_RANGE
    font_displacement_probability: float = font.EXTENDED_FONT_DISPLACEMENT_PROBABILITY
    font_dx_range: tuple[float, float] = font.EXTENDED_FONT_DX_RANGE
    font_dy_range: tuple[float, float] = font.EXTENDED_FONT_DY_RANGE

    @classmethod
    def safe(cls):
        return cls(
            font_category_weights=font.SAFE_FONT_CATEGORY_WEIGHTS,
            font_bold_probability=font.FONT_BOLD_PROBABILITY,
            font_scale_range=font.FONT_SCALE_RANGE,
            font_distortion_probability=font.SAFE_FONT_DISTORTION_PROBABILITY,
            font_sx_range=font.SAFE_FONT_SX_RANGE,
            font_sy_range=font.SAFE_FONT_SY_RANGE,
            font_displacement_probability=font.SAFE_FONT_DISPLACEMENT_PROBABILITY,
            font_dx_range=font.SAFE_FONT_DX_RANGE,
            font_dy_range=font.SAFE_FONT_DY_RANGE,
        )

    @classmethod
    def extended(cls):
        return cls(
            font_category_weights=font.EXTENDED_FONT_CATEGORY_WEIGHTS,
            font_bold_probability=font.FONT_BOLD_PROBABILITY,
            font_scale_range=font.FONT_SCALE_RANGE,
            font_distortion_probability=font.EXTENDED_FONT_DISTORTION_PROBABILITY,
            font_sx_range=font.EXTENDED_FONT_SX_RANGE,
            font_sy_range=font.EXTENDED_FONT_SY_RANGE,
            font_displacement_probability=font.EXTENDED_FONT_DISPLACEMENT_PROBABILITY,
            font_dx_range=font.EXTENDED_FONT_DX_RANGE,
            font_dy_range=font.EXTENDED_FONT_DY_RANGE,
        )

    def __post_init__(self):
        validate_weights(self.font_category_weights, set(font.EXTENDED_FONT_CATEGORY_WEIGHTS), "font_category_weights")
        object.__setattr__(self, "font_category_weights", dict(self.font_category_weights))
        for name in ("font_bold_probability", "font_distortion_probability", "font_displacement_probability"):
            _number(getattr(self, name), name, 0, 1)
        scale = _range(self.font_scale_range, "font_scale_range", .9)
        if scale[0] < .3:
            raise ValueError("Invalid range: font_scale_range")
        object.__setattr__(self, "font_scale_range", scale)
        for name in ("font_sx_range", "font_sy_range", "font_dx_range", "font_dy_range"):
            value = getattr(self, name)
            if (not isinstance(value, (tuple, list)) or len(value) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
                    or value[0] > value[1]
                    or (name in ("font_sx_range", "font_sy_range") and value[0] <= 0)):
                raise ValueError(f"Invalid range: {name}")
            object.__setattr__(self, name, tuple(value))
