"""Defaults and validation for phase dataset generation."""
from dataclasses import dataclass, field, fields
from copy import deepcopy
import math

from synthetic_scenes.sampling_next.policy import SamplingPolicy
from synthetic_scenes.sampling_next.utils import validate_weights

from .targets import OCCUPANCY_MODES

@dataclass(frozen=True)
class GeometrySamplingConfig:
    """Shared screenshot sampling policy and geometry source objectives."""
    policy: SamplingPolicy = field(default_factory=SamplingPolicy)
    scene_mode: dict = field(default_factory=lambda: {'desktop': 80, 'game': 20})
    negative_fraction: float = .15
    standalone_image_budget: dict = field(default_factory=lambda: {'max_dimension': 4096, 'max_pixels': 12_000_000})

    def __post_init__(self):
        if not isinstance(self.policy, SamplingPolicy):
            raise ValueError('policy must be a SamplingPolicy')
        for name in ('policy', 'scene_mode', 'standalone_image_budget'):
            object.__setattr__(self, name, deepcopy(getattr(self, name)))
        validate_weights(self.scene_mode, {'desktop', 'game'}, 'scene_mode')
        if (type(self.negative_fraction) not in (int, float)
                or not math.isfinite(self.negative_fraction) or not 0 <= self.negative_fraction <= 1):
            raise ValueError('negative_fraction must be between zero and one')
        budget = self.standalone_image_budget
        if (not isinstance(budget, dict) or set(budget) != {'max_dimension', 'max_pixels'}
                or any(type(value) is not int or value < 1 for value in budget.values())):
            raise ValueError('Invalid standalone image budget')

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
    seed: int = 42
    workers: int = 1
    sampling: GeometrySamplingConfig = field(default_factory=GeometrySamplingConfig)
    transition_ratio: float = .25
    occupancy_target_mode: str = 'smooth'
    max_attempts: int = 30
    png_compression: int = 1
    progress: bool = True

    def __post_init__(self):
        if not isinstance(self.sampling, GeometrySamplingConfig):
            raise ValueError('sampling must be a GeometrySamplingConfig')
        object.__setattr__(self, 'sampling', deepcopy(self.sampling))
        if any(type(n) is not int or n < 0 for n in (self.train, self.val, self.test, self.seed)):
            raise ValueError('counts and seed must be nonnegative integers')
        if type(self.workers) is not int or self.workers < 1 or type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError('workers and max_attempts must be positive integers')
        if type(self.png_compression) is not int or not 0 <= self.png_compression <= 9:
            raise ValueError('png_compression must be in 0..9')
        if (type(self.transition_ratio) not in (int, float) or not math.isfinite(self.transition_ratio)
                or self.transition_ratio <= 0):
            raise ValueError('transition_ratio must be finite and positive')
        if self.occupancy_target_mode not in OCCUPANCY_MODES:
            raise ValueError('invalid occupancy target mode')
        if type(self.progress) is not bool:
            raise ValueError('progress must be a boolean')

    def to_dict(self):
        return {item.name: (self.sampling.to_dict() if item.name == 'sampling' else deepcopy(getattr(self, item.name)))
                for item in fields(self)}

    @classmethod
    def from_dict(cls, data):
        values = deepcopy(data)
        values['sampling'] = GeometrySamplingConfig.from_dict(values['sampling'])
        return cls(**values)
