"""Validated ordinary gameplay sampling policy."""
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields

from synthetic_scenes.sampling.constants import gameplay as defaults
from synthetic_scenes.sampling.policies.utils import _number, _range
from synthetic_scenes.sampling.utils import validate_weights


@dataclass(frozen=True)
class GameplayOptions:
    starting_marker_probability: float = defaults.STARTING_MARKER_PROBABILITY
    remote_click_probability: float = defaults.REMOTE_CLICK_PROBABILITY
    remote_flag_probability: float = defaults.REMOTE_FLAG_PROBABILITY
    no_flag_probability: float = defaults.NO_FLAG_PROBABILITY
    flag_rate_range: tuple = defaults.FLAG_RATE_RANGE
    wrong_flag_probability: float = defaults.WRONG_FLAG_PROBABILITY
    wrong_flag_ratio_range: tuple = defaults.WRONG_FLAG_RATIO_RANGE
    question_mark_probability: float = defaults.QUESTION_MARK_PROBABILITY
    question_mark_ratio_range: tuple = defaults.QUESTION_MARK_RATIO_RANGE

    def __post_init__(self):
        for name in ("starting_marker_probability", "remote_click_probability", "remote_flag_probability",
                     "no_flag_probability", "wrong_flag_probability", "question_mark_probability"):
            _number(getattr(self, name), name, 0, 1)
        for name in ("flag_rate_range", "wrong_flag_ratio_range", "question_mark_ratio_range"):
            object.__setattr__(self, name, _range(getattr(self, name), name, 1))
        if (self.wrong_flag_probability and self.question_mark_probability
                and self.wrong_flag_ratio_range[1] + self.question_mark_ratio_range[1] > 1):
            raise ValueError("Combined conversion ratios exceed one")


@dataclass(frozen=True)
class GameplayPolicy(GameplayOptions):
    progress_category_weights: dict = field(default_factory=lambda: dict(defaults.PROGRESS_CATEGORY_WEIGHTS))
    progress_ranges: dict = field(default_factory=lambda: dict(defaults.PROGRESS_RANGES))
    finished_status_weights: dict = field(default_factory=lambda: dict(defaults.FINISHED_STATUS_WEIGHTS))
    lost_progress_range: tuple = defaults.LOST_PROGRESS_RANGE
    elapsed_seconds_range: tuple = defaults.ELAPSED_SECONDS_RANGE

    def __post_init__(self):
        super().__post_init__()
        for name in ("progress_category_weights", "progress_ranges", "finished_status_weights"):
            object.__setattr__(self, name, deepcopy(getattr(self, name)))
        validate_weights(self.progress_category_weights, set(defaults.PROGRESS_CATEGORY_WEIGHTS), "progress_category_weights")
        validate_weights(self.finished_status_weights, set(defaults.FINISHED_STATUS_WEIGHTS), "finished_status_weights")
        if (set(self.progress_ranges) not in (set(defaults.PROGRESS_RANGES), set(defaults.PROGRESS_RANGES) - {"very_early"})
                or (self.progress_category_weights.get("very_early", 0) > 0 and "very_early" not in self.progress_ranges)):
            raise ValueError("Invalid progress ranges")
        for category, bounds in self.progress_ranges.items():
            bounds = _range(bounds, category, 1)
            if not 0 < bounds[0] <= bounds[1] < 1:
                raise ValueError("Active progress must be inside (0, 1)")
            self.progress_ranges[category] = bounds
        object.__setattr__(self, "lost_progress_range", _range(self.lost_progress_range, "lost_progress", 1))
        bounds = self.elapsed_seconds_range
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or any(type(x) is not int or x < 0 for x in bounds) or bounds[0] > bounds[1]:
            raise ValueError("Invalid elapsed seconds range")
        object.__setattr__(self, "elapsed_seconds_range", tuple(bounds))

    def options(self):
        return {item.name: getattr(self, item.name) for item in fields(GameplayOptions)}

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        expected = {item.name for item in fields(cls)}
        if set(data) != expected:
            raise ValueError(f"Invalid gameplay policy fields: {sorted(set(data) ^ expected)}")
        return cls(**data)
