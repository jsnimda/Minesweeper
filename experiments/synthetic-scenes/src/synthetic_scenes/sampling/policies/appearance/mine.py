"""Mine sampling policy."""
from dataclasses import dataclass, field

from synthetic_scenes.sampling.constants.appearance import mine
from synthetic_scenes.sampling.policies.utils import _finite_range, _number
from synthetic_scenes.sampling.utils import validate_weights


@dataclass(frozen=True)
class MinePolicy:
    mine_design_weights: dict[str, float] = field(default_factory=lambda: dict(mine.MINE_DESIGN_WEIGHTS))
    windows7_mine_variant_weights: dict[str, float] = field(default_factory=lambda: dict(mine.WINDOWS7_MINE_VARIANT_WEIGHTS))
    mine_flip_probability: float = mine.MINE_FLIP_PROBABILITY
    mine_rotation_probability: float = mine.MINE_ROTATION_PROBABILITY
    mine_distortion_probability: float = mine.MINE_DISTORTION_PROBABILITY
    mine_displacement_probability: float = mine.MINE_DISPLACEMENT_PROBABILITY
    mine_rotation_range: tuple[float, float] = mine.MINE_ROTATION_RANGE
    mine_scale_range: tuple[float, float] = mine.MINE_SCALE_RANGE
    mine_sx_range: tuple[float, float] = mine.MINE_SX_RANGE
    mine_sy_range: tuple[float, float] = mine.MINE_SY_RANGE
    mine_dx_range: tuple[float, float] = mine.MINE_DX_RANGE
    mine_dy_range: tuple[float, float] = mine.MINE_DY_RANGE

    @classmethod
    def safe(cls):
        return cls(mine_design_weights={**mine.MINE_DESIGN_WEIGHTS, "asterisk": 0})

    @classmethod
    def extended(cls):
        return cls()

    def __post_init__(self):
        validate_weights(self.mine_design_weights, set(mine.MINE_DESIGN_WEIGHTS), "mine_design_weights")
        object.__setattr__(self, "mine_design_weights", dict(self.mine_design_weights))
        validate_weights(self.windows7_mine_variant_weights, set(mine.WINDOWS7_MINE_VARIANT_WEIGHTS), "windows7_mine_variant_weights")
        object.__setattr__(self, "windows7_mine_variant_weights", dict(self.windows7_mine_variant_weights))
        _number(self.mine_flip_probability, "mine_flip_probability", 0, 1)
        _number(self.mine_rotation_probability, "mine_rotation_probability", 0, 1)
        _number(self.mine_distortion_probability, "mine_distortion_probability", 0, 1)
        _number(self.mine_displacement_probability, "mine_displacement_probability", 0, 1)
        object.__setattr__(self, "mine_rotation_range", _finite_range(self.mine_rotation_range, "mine_rotation_range"))
        object.__setattr__(self, "mine_scale_range", _finite_range(self.mine_scale_range, "mine_scale_range", positive=True))
        object.__setattr__(self, "mine_sx_range", _finite_range(self.mine_sx_range, "mine_sx_range", positive=True))
        object.__setattr__(self, "mine_sy_range", _finite_range(self.mine_sy_range, "mine_sy_range", positive=True))
        object.__setattr__(self, "mine_dx_range", _finite_range(self.mine_dx_range, "mine_dx_range"))
        object.__setattr__(self, "mine_dy_range", _finite_range(self.mine_dy_range, "mine_dy_range"))
