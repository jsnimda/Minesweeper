"""Configuration for the forthcoming shared-sampler dataset generator."""
from copy import deepcopy
from dataclasses import dataclass, field, fields

from synthetic_scenes.generation_config import (DEFAULT_SEED, DEFAULT_WORKERS, DEFAULT_PNG_COMPRESSION,
    DEFAULT_PROGRESS, default_image_budget, validate_counts_and_seed, validate_workers_and_attempts,
    validate_generation_png, validate_progress, validate_image_budget)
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
    seed: int = DEFAULT_SEED
    workers: int = DEFAULT_WORKERS
    png_compression: int = DEFAULT_PNG_COMPRESSION
    max_attempts: int = 30
    progress: bool = DEFAULT_PROGRESS
    standalone_source_budget: dict = field(default_factory=default_image_budget)
    sampling: SamplingPolicy = field(default_factory=default_sampling_policy)

    def __post_init__(self):
        validate_counts_and_seed(self.train, self.val, self.test, self.seed)
        validate_workers_and_attempts(self.workers, self.max_attempts)
        validate_generation_png('pillow', self.png_compression)
        validate_progress(self.progress)
        budget = self.standalone_source_budget
        validate_image_budget(budget)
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
