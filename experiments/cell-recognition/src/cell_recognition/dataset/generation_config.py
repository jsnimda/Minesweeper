"""Configuration for the forthcoming shared-sampler dataset generator."""
from copy import deepcopy
from dataclasses import dataclass, field, fields

from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.policies.board import BoardPolicy
from synthetic_scenes.sampling.policies.gameplay import GameplayPolicy

from .constants import PRESETS, PRESET_SEEDS, SPLITS


def default_sampling_policy() -> SamplingPolicy:
    """Return the cell dataset's overrides of the shared sampling defaults."""
    gameplay = GameplayPolicy()
    return SamplingPolicy(
        board=BoardPolicy(mine_density_range=(.20, .40), use_standard_mine_counts=False),
        gameplay=GameplayPolicy(
            generation_mode="balanced",
            progress_category_weights={"hidden": 0, "early": 0, "mid": 50, "late": 0, "finished": 50},
            progress_ranges={**gameplay.progress_ranges, "mid": (.10, .90)},
            finished_status_weights={"won": 40, "lost": 60},
            lost_progress_range=(.10, .90),
        ),
    )


@dataclass(frozen=True)
class GenerationConfig:
    train: int = 40
    val: int = 12
    test: int = 12
    seed: int = 42
    workers: int = 1
    png_compression: int = 1
    max_attempts: int = 30
    progress: bool = True
    standalone_source_budget: dict = field(default_factory=lambda: {"max_dimension": 4096, "max_pixels": 12_000_000})
    sampling: SamplingPolicy = field(default_factory=default_sampling_policy)

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.train, self.val, self.test, self.seed)):
            raise ValueError("counts and seed must be nonnegative integers")
        if type(self.workers) is not int or self.workers < 1 or type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("workers and max_attempts must be positive integers")
        if type(self.png_compression) is not int or not 0 <= self.png_compression <= 9:
            raise ValueError("png_compression must be in 0..9")
        if type(self.progress) is not bool:
            raise ValueError("progress must be a boolean")
        budget = self.standalone_source_budget
        if (not isinstance(budget, dict) or set(budget) != {"max_dimension", "max_pixels"}
                or any(type(value) is not int or value < 1 for value in budget.values())):
            raise ValueError("Invalid standalone source budget")
        if not isinstance(self.sampling, SamplingPolicy):
            raise ValueError("sampling must be a SamplingPolicy")
        object.__setattr__(self, "standalone_source_budget", deepcopy(budget))
        object.__setattr__(self, "sampling", deepcopy(self.sampling))

    def to_dict(self):
        return {item.name: (self.sampling.to_dict() if item.name == "sampling" else deepcopy(getattr(self, item.name)))
                for item in fields(self)}

    @classmethod
    def from_dict(cls, data):
        values = deepcopy(data)
        values["sampling"] = SamplingPolicy.from_dict(values["sampling"])
        return cls(**values)


def preset(name: str, **overrides) -> GenerationConfig:
    """Build a new-generation configuration for a named dataset size."""
    if name not in PRESETS:
        raise ValueError(f"unknown dataset preset: {name!r}")
    values = dict(zip(SPLITS, PRESETS[name], strict=True)) | {"seed": PRESET_SEEDS[name]} | overrides
    if values["seed"] is None:
        values["seed"] = PRESET_SEEDS[name]
    return GenerationConfig(**values)
