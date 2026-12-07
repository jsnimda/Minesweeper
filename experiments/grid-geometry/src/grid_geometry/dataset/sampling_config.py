"""Defaults and validation for phase dataset generation."""
from dataclasses import dataclass, field, fields
from copy import deepcopy
import math

from synthetic_scenes.generation_config import (DEFAULT_SEED, DEFAULT_WORKERS, DEFAULT_PNG_COMPRESSION,
    DEFAULT_PROGRESS, default_image_budget, validate_counts_and_seed, validate_workers_and_attempts,
    validate_generation_png, validate_progress, validate_image_budget)
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.utils import validate_weights

from .targets import OCCUPANCY_MODES

@dataclass(frozen=True)
class GeometrySamplingConfig:
    """Shared screenshot sampling policy and geometry source objectives."""
    policy: SamplingPolicy = field(default_factory=SamplingPolicy)
    scene_mode: dict = field(default_factory=lambda: {'desktop': 80, 'game': 20})
    negative_fraction: float = .15
    standalone_image_budget: dict = field(default_factory=default_image_budget)

    def __post_init__(self):
        if not isinstance(self.policy, SamplingPolicy):
            raise ValueError('policy must be a SamplingPolicy')
        for name in ('policy', 'scene_mode', 'standalone_image_budget'):
            object.__setattr__(self, name, deepcopy(getattr(self, name)))
        validate_weights(self.scene_mode, {'desktop', 'game'}, 'scene_mode')
        if (type(self.negative_fraction) not in (int, float)
                or not math.isfinite(self.negative_fraction) or not 0 <= self.negative_fraction <= 1):
            raise ValueError('negative_fraction must be between zero and one')
        validate_image_budget(self.standalone_image_budget)

    def to_dict(self):
        return {'policy': self.policy.to_dict(), 'scene_mode': deepcopy(self.scene_mode),
                'negative_fraction': self.negative_fraction,
                'standalone_image_budget': deepcopy(self.standalone_image_budget)}

    @classmethod
    def from_dict(cls, data):
        data = deepcopy(data)
        data['policy'] = SamplingPolicy.from_dict(data['policy'])
        return cls(**data)


@dataclass(frozen=True)
class GenerationConfig:
    train: int = 40
    val: int = 12
    test: int = 12
    seed: int = DEFAULT_SEED
    workers: int = DEFAULT_WORKERS
    sampling: GeometrySamplingConfig = field(default_factory=GeometrySamplingConfig)
    transition_ratio: float = .25
    occupancy_target_mode: str = 'smooth'
    max_attempts: int = 30
    png_compression: int = DEFAULT_PNG_COMPRESSION
    progress: bool = DEFAULT_PROGRESS

    def __post_init__(self):
        if not isinstance(self.sampling, GeometrySamplingConfig):
            raise ValueError('sampling must be a GeometrySamplingConfig')
        object.__setattr__(self, 'sampling', deepcopy(self.sampling))
        validate_counts_and_seed(self.train, self.val, self.test, self.seed)
        validate_workers_and_attempts(self.workers, self.max_attempts)
        validate_generation_png('pillow', self.png_compression)
        validate_progress(self.progress)
        if (type(self.transition_ratio) not in (int, float) or not math.isfinite(self.transition_ratio)
                or self.transition_ratio <= 0):
            raise ValueError('transition_ratio must be finite and positive')
        if self.occupancy_target_mode not in OCCUPANCY_MODES:
            raise ValueError('invalid occupancy target mode')

    def to_dict(self):
        return {item.name: (self.sampling.to_dict() if item.name == 'sampling' else deepcopy(getattr(self, item.name)))
                for item in fields(self)}

    @classmethod
    def from_dict(cls, data):
        values = deepcopy(data)
        values['sampling'] = GeometrySamplingConfig.from_dict(values['sampling'])
        return cls(**values)
