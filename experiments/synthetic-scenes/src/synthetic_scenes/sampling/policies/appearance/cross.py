from dataclasses import dataclass, field

from synthetic_scenes.minesweeper.geometry import CROSS_CAP_EXTENSIONS, validate_cross, validate_cross_minimum
from synthetic_scenes.sampling.constants.appearance import cross
from synthetic_scenes.sampling.policies.utils import _finite_range
from synthetic_scenes.sampling.utils import validate_weights


@dataclass(frozen=True)
class CrossPolicy:
    starting_marker_span_range: tuple[float, float] = cross.STARTING_MARKER_SPAN_RANGE
    starting_marker_thickness_range: tuple[float, float] = cross.STARTING_MARKER_THICKNESS_RANGE
    wrong_flag_span_range: tuple[float, float] = cross.WRONG_FLAG_SPAN_RANGE
    wrong_flag_thickness_range: tuple[float, float] = cross.WRONG_FLAG_THICKNESS_RANGE
    cross_cap_weights: dict[str, float] = field(default_factory=lambda: dict(cross.CROSS_CAP_WEIGHTS))
    min_cross_stroke_width: float = cross.MIN_CROSS_STROKE_WIDTH

    def __post_init__(self):
        validate_cross_minimum(self.min_cross_stroke_width)
        validate_weights(self.cross_cap_weights, set(CROSS_CAP_EXTENSIONS), "cross_cap_weights")
        object.__setattr__(self, "cross_cap_weights", dict(self.cross_cap_weights))
        for role, minimum in (
            ("starting_marker", max(1.0, self.min_cross_stroke_width)),
            ("wrong_flag", self.min_cross_stroke_width),
        ):
            for parameter in ("span", "thickness"):
                name = f"{role}_{parameter}_range"
                object.__setattr__(self, name, _finite_range(getattr(self, name), name, positive=True))
            for cap, weight in self.cross_cap_weights.items():
                if weight:
                    validate_cross(getattr(self, f"{role}_span_range")[1],
                                   getattr(self, f"{role}_thickness_range")[1],
                                   cap, minimum)
