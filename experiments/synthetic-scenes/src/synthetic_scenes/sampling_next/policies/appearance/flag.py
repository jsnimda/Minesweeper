"""Flag sampling policy."""
from dataclasses import dataclass, field

from synthetic_scenes.sampling_next.constants.appearance import flag
from synthetic_scenes.sampling_next.policies.utils import _finite_range, _number
from synthetic_scenes.sampling_next.utils import validate_weights


@dataclass(frozen=True)
class FlagPolicy:
    flag_design_weights: dict[str, float] = field(default_factory=lambda: dict(flag.FLAG_DESIGN_WEIGHTS))
    flag_base_weights: dict[str, float] = field(default_factory=lambda: dict(flag.FLAG_BASE_WEIGHTS))
    modern_flag_base_weights: dict[str, float] = field(default_factory=lambda: dict(flag.MODERN_FLAG_BASE_WEIGHTS))
    independent_flag_probability: float = flag.INDEPENDENT_FLAG_PROBABILITY
    flag_flip_probability: float = flag.FLAG_FLIP_PROBABILITY
    flag_rotation_probability: float = flag.FLAG_ROTATION_PROBABILITY
    flag_distortion_probability: float = flag.FLAG_DISTORTION_PROBABILITY
    flag_displacement_probability: float = flag.FLAG_DISPLACEMENT_PROBABILITY
    flag_rotation_range: tuple[float, float] = flag.FLAG_ROTATION_RANGE
    flag_scale_range: tuple[float, float] = flag.FLAG_SCALE_RANGE
    flag_sx_range: tuple[float, float] = flag.FLAG_SX_RANGE
    flag_sy_range: tuple[float, float] = flag.FLAG_SY_RANGE
    flag_dx_range: tuple[float, float] = flag.FLAG_DX_RANGE
    flag_dy_range: tuple[float, float] = flag.FLAG_DY_RANGE

    def __post_init__(self):
        validate_weights(self.flag_design_weights, set(flag.FLAG_DESIGN_WEIGHTS), "flag_design_weights")
        object.__setattr__(self, "flag_design_weights", dict(self.flag_design_weights))
        validate_weights(self.flag_base_weights, set(flag.FLAG_BASE_WEIGHTS), "flag_base_weights")
        object.__setattr__(self, "flag_base_weights", dict(self.flag_base_weights))
        validate_weights(self.modern_flag_base_weights, set(flag.MODERN_FLAG_BASE_WEIGHTS), "modern_flag_base_weights")
        object.__setattr__(self, "modern_flag_base_weights", dict(self.modern_flag_base_weights))
        _number(self.independent_flag_probability, "independent_flag_probability", 0, 1)
        _number(self.flag_flip_probability, "flag_flip_probability", 0, 1)
        _number(self.flag_rotation_probability, "flag_rotation_probability", 0, 1)
        _number(self.flag_distortion_probability, "flag_distortion_probability", 0, 1)
        _number(self.flag_displacement_probability, "flag_displacement_probability", 0, 1)
        object.__setattr__(self, "flag_rotation_range", _finite_range(self.flag_rotation_range, "flag_rotation_range"))
        object.__setattr__(self, "flag_scale_range", _finite_range(self.flag_scale_range, "flag_scale_range", positive=True))
        object.__setattr__(self, "flag_sx_range", _finite_range(self.flag_sx_range, "flag_sx_range", positive=True))
        object.__setattr__(self, "flag_sy_range", _finite_range(self.flag_sy_range, "flag_sy_range", positive=True))
        object.__setattr__(self, "flag_dx_range", _finite_range(self.flag_dx_range, "flag_dx_range"))
        object.__setattr__(self, "flag_dy_range", _finite_range(self.flag_dy_range, "flag_dy_range"))
