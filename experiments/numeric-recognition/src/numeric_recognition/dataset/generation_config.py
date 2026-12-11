"""Numeric crop dataset profiles and shared sampling overrides."""
from copy import deepcopy
from dataclasses import dataclass, field, fields
from random import Random
import math
import os

from synthetic_scenes.generation import sample_attempt_seed
from synthetic_scenes.generation_config import (
    default_image_budget, validate_counts_and_seed, validate_workers_and_attempts,
    validate_generation_png, validate_progress, validate_image_budget,
)
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.policies.capture import CapturePolicy
from synthetic_scenes.sampling.policies.game_ui import GameUIPolicy

SPLITS = ("train", "val", "test")
STYLES = ("classic", "windows7", "microsoft", "google", "flat", "rounded")
COMPONENTS = ("mine_counter", "timer")
PRESETS = {
    "smoke": (240, 120, 120),
    "development": (30_000, 3_000, 3_000),
    "extended": (150_000, 15_000, 15_000),
    "evaluation_only": (0, 0, 6_000),
}
PRESET_SEEDS = {
    "smoke": 42,
    "development": 43,
    "extended": 45,
    "evaluation_only": 44,
}
HEIGHT_WEIGHTS = {(6, 7): 5, (8, 11): 15, (12, 19): 30, (20, 31): 30,
                  (32, 48): 15, (49, 72): 5}


def default_sampling_policy():
    return SamplingPolicy(game_ui=GameUIPolicy(numeric_mixed_probability=.85),
                          capture=CapturePolicy(resize_probability=.5,
                              blur_weights={0.: 80, .3: 15, .6: 5},
                              brightness_range=(.85, 1.15), contrast_range=(.85, 1.15)))


@dataclass(frozen=True)
class GenerationConfig:
    train: int = 240
    val: int = 120
    test: int = 120
    seed: int = 42
    workers: int = field(default_factory=lambda: os.process_cpu_count() or 1)
    max_attempts: int = 40
    png_compression: int = 1
    progress: bool = True
    render_mode: str = "numeric"  # "numeric" or "full_region"
    controlled_probability: float = .6
    min_ink_height: float = 5.
    min_ink_width: float = 3.
    standalone_source_budget: dict = field(default_factory=default_image_budget)
    sampling: SamplingPolicy = field(default_factory=default_sampling_policy)

    def __post_init__(self):
        validate_counts_and_seed(self.train, self.val, self.test, self.seed)
        validate_workers_and_attempts(self.workers, self.max_attempts)
        validate_generation_png('pillow', self.png_compression)
        validate_progress(self.progress)
        validate_image_budget(self.standalone_source_budget)
        if self.render_mode not in ("numeric", "full_region"):
            raise ValueError("Invalid numeric render mode")
        if type(self.controlled_probability) not in (float, int) or not 0 <= self.controlled_probability <= 1:
            raise ValueError('Invalid controlled probability')
        for name in ('min_ink_height', 'min_ink_width'):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'Invalid {name}')
        if not isinstance(self.sampling, SamplingPolicy) or self.sampling.gameplay.generation_mode != 'normal':
            raise ValueError('Numeric generation requires a normal shared sampling policy')
        object.__setattr__(self, 'sampling', deepcopy(self.sampling))
        object.__setattr__(self, 'standalone_source_budget', deepcopy(self.standalone_source_budget))

    def to_dict(self):
        return {f.name: (self.sampling.to_dict() if f.name == 'sampling' else deepcopy(getattr(self, f.name)))
                for f in fields(self)}

    @classmethod
    def from_dict(cls, data):
        return cls(**{'render_mode': 'full_region', **data, 'sampling': SamplingPolicy.from_dict(data['sampling'])})


def preset(name, **overrides):
    if name == "evaluation":  # Historical API alias.
        name = "evaluation_only"
    if name not in PRESETS:
        raise ValueError(f'Unknown dataset preset: {name!r}')
    return GenerationConfig(**(dict(zip(SPLITS, PRESETS[name], strict=True)) |
                               {"seed": PRESET_SEEDS[name]} | overrides))


def sample_assignments(seed, split, count):
    """Balance style/component counts to within one, independently of retries."""
    if split not in SPLITS or type(count) is not int or count < 0:
        raise ValueError('Invalid split or sample count')
    rng = Random(sample_attempt_seed(seed, split, 0, 0, 'assignments'))
    pairs = [(style, component) for style in STYLES for component in COMPONENTS]
    rng.shuffle(pairs)
    assignments = [pairs[i % len(pairs)] for i in range(count)]
    rng.shuffle(assignments)
    return assignments
