"""Validated ordinary gameplay sampling policy."""
from copy import deepcopy
from dataclasses import asdict, dataclass, field

from synthetic_scenes.sampling.constants import gameplay as defaults
from synthetic_scenes.sampling.policies.utils import _number, _range
from synthetic_scenes.sampling.utils import validate_weights


@dataclass(frozen=True)
class GameplayPolicy:
    progress_category_weights: dict = field(default_factory=lambda: dict(defaults.PROGRESS_CATEGORY_WEIGHTS))
    progress_ranges: dict = field(default_factory=lambda: dict(defaults.PROGRESS_RANGES))
    finished_status_weights: dict = field(default_factory=lambda: dict(defaults.FINISHED_STATUS_WEIGHTS))
    lost_progress_range: tuple = defaults.LOST_PROGRESS_RANGE
    elapsed_seconds_range: tuple = defaults.ELAPSED_SECONDS_RANGE
    generation_mode: str = "normal"
    question_mark_probability: float = defaults.QUESTION_MARK_PROBABILITY
    question_mark_count_range: tuple = defaults.QUESTION_MARK_COUNT_RANGE

    def __post_init__(self):
        if not isinstance(self.generation_mode, str) or self.generation_mode not in ("normal", "balanced"):
            raise ValueError("Invalid gameplay generation_mode")
        for name in ("progress_category_weights", "progress_ranges", "finished_status_weights"):
            object.__setattr__(self, name, deepcopy(getattr(self, name)))
        validate_weights(self.progress_category_weights, set(defaults.PROGRESS_CATEGORY_WEIGHTS), "progress_category_weights")
        validate_weights(self.finished_status_weights, set(defaults.FINISHED_STATUS_WEIGHTS), "finished_status_weights")
        if set(self.progress_ranges) != set(defaults.PROGRESS_RANGES):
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
        _number(self.question_mark_probability, "question_mark_probability", 0, 1)
        bounds = self.question_mark_count_range
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or any(type(x) is not int or x <= 0 for x in bounds) or bounds[0] > bounds[1]):
            raise ValueError("Invalid question_mark_count_range")
        object.__setattr__(self, "question_mark_count_range", tuple(bounds))

    def to_dict(self):
        data = asdict(self)
        if not getattr(self, "_serialize_generation_mode", True):
            data.pop("generation_mode")
        for name in getattr(self, "_omitted_question_mark_fields", ()):
            data.pop(name)
        return data

    @classmethod
    def from_dict(cls, data):
        values = deepcopy(data)
        omitted = tuple(name for name in ("question_mark_probability", "question_mark_count_range") if name not in values)
        if "question_mark_probability" in omitted:
            values["question_mark_probability"] = 0
        policy = cls(**values)
        object.__setattr__(policy, "_omitted_question_mark_fields", omitted)
        # Preserve the field omission in historical policy snapshots.
        if "generation_mode" not in data:
            object.__setattr__(policy, "_serialize_generation_mode", False)
        return policy
