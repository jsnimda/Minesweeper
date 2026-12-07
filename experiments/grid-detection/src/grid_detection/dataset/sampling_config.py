"""Detection-specific scene selection and shared sampling policy."""
from dataclasses import dataclass, field
from copy import deepcopy

from synthetic_scenes.generation_config import default_image_budget, validate_image_budget
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.utils import validate_weights


@dataclass(frozen=True)
class DetectionSamplingConfig:
    policy: SamplingPolicy = field(default_factory=SamplingPolicy)
    scene_mode: dict = field(default_factory=lambda: {'desktop': 80, 'game': 20})
    standalone_image_budget: dict = field(default_factory=default_image_budget)

    def __post_init__(self):
        if not isinstance(self.policy, SamplingPolicy):
            raise ValueError('policy must be a SamplingPolicy')
        object.__setattr__(self, 'policy', deepcopy(self.policy))
        object.__setattr__(self, 'scene_mode', deepcopy(self.scene_mode))
        object.__setattr__(self, 'standalone_image_budget', deepcopy(self.standalone_image_budget))
        validate_weights(self.scene_mode, {'desktop', 'game'}, 'scene_mode')
        validate_image_budget(self.standalone_image_budget)

    def to_dict(self):
        return {'policy': self.policy.to_dict(), 'scene_mode': deepcopy(self.scene_mode),
                'standalone_image_budget': deepcopy(self.standalone_image_budget)}
