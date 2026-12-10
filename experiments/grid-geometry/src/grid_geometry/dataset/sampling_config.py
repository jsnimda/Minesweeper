"""Defaults and validation for phase dataset generation."""
from dataclasses import dataclass, field, fields
from copy import deepcopy

from synthetic_scenes.generation_config import (DEFAULT_SEED, DEFAULT_WORKERS, DEFAULT_PNG_COMPRESSION,
    DEFAULT_PROGRESS, default_image_budget, validate_counts_and_seed, validate_workers_and_attempts,
    validate_generation_png, validate_progress, validate_image_budget)
from synthetic_scenes.sampling.policy import SamplingPolicy
from ..sampling import ObservationPolicy
from ..sampling.source_policy import default_geometry_source_policy

from .targets import validate_boundary_parameters

@dataclass(frozen=True)
class GeometrySamplingConfig:
    """Shared scene policy and controlled observation policy."""
    policy: SamplingPolicy = field(default_factory=default_geometry_source_policy)
    observation: ObservationPolicy = field(default_factory=ObservationPolicy)
    standalone_image_budget: dict = field(default_factory=default_image_budget)

    def __post_init__(self):
        if not isinstance(self.policy, SamplingPolicy):
            raise ValueError("policy must be a SamplingPolicy")
        if self.policy.capture.resize_probability != 0.0:
            raise ValueError("geometry generation requires capture resize_probability=0.0")
        supported = {"NEAREST", "BILINEAR", "BICUBIC", "LANCZOS"}
        if any(weight > 0 and method not in supported
               for weights in (self.policy.capture.resampling_weights or {}, self.policy.capture.upsampling_weights or {},
                               self.policy.capture.downsampling_weights or {})
               for method, weight in weights.items()):
            raise ValueError("geometry observation resampling supports NEAREST, BILINEAR, BICUBIC and LANCZOS")
        if not isinstance(self.observation, ObservationPolicy):
            raise ValueError("observation must be an ObservationPolicy")
        for name in ("policy", "observation", "standalone_image_budget"):
            object.__setattr__(self, name, deepcopy(getattr(self, name)))
        validate_image_budget(self.standalone_image_budget)

    def to_dict(self):
        return {
            "policy": self.policy.to_dict(),
            "observation": self.observation.to_dict(),
            "standalone_image_budget": deepcopy(self.standalone_image_budget),
        }

    @classmethod
    def from_dict(cls, data):
        values = deepcopy(data)
        values["policy"] = SamplingPolicy.from_dict(values["policy"])
        values["observation"] = ObservationPolicy.from_dict(values["observation"])
        return cls(**values)


@dataclass(frozen=True)
class GenerationConfig:
    train: int = 80
    val: int = 20
    test: int = 20
    seed: int = DEFAULT_SEED
    workers: int = DEFAULT_WORKERS
    sampling: GeometrySamplingConfig = field(default_factory=GeometrySamplingConfig)
    boundary_width_ratio: float = .25
    boundary_min_width: float = 2.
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
        validate_boundary_parameters(self.boundary_width_ratio, self.boundary_min_width)

    def to_dict(self):
        return {item.name: (self.sampling.to_dict() if item.name == 'sampling' else deepcopy(getattr(self, item.name)))
                for item in fields(self)}

    @classmethod
    def from_dict(cls, data):
        values = deepcopy(data)
        values['sampling'] = GeometrySamplingConfig.from_dict(values['sampling'])
        return cls(**values)
