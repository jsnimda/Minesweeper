"""Detection-specific scene selection and shared sampling policy."""
from dataclasses import dataclass, field
from copy import deepcopy

from synthetic_scenes.sampling_next.policy import SamplingPolicy
from synthetic_scenes.sampling_next.utils import validate_weights


@dataclass(frozen=True)
class DetectionSamplingConfig:
    policy: SamplingPolicy = field(default_factory=SamplingPolicy)
    scene_mode: dict = field(default_factory=lambda: {'desktop': 80, 'game': 20})
    standalone_image_budget: dict = field(default_factory=lambda: {'max_dimension': 4096, 'max_pixels': 12_000_000})

    def __post_init__(self):
        if not isinstance(self.policy, SamplingPolicy):
            raise ValueError('policy must be a SamplingPolicy')
        object.__setattr__(self, 'policy', deepcopy(self.policy))
        object.__setattr__(self, 'scene_mode', deepcopy(self.scene_mode))
        object.__setattr__(self, 'standalone_image_budget', deepcopy(self.standalone_image_budget))
        validate_weights(self.scene_mode, {'desktop', 'game'}, 'scene_mode')
        if (set(self.standalone_image_budget) != {'max_dimension', 'max_pixels'} or
                any(type(v) is not int or v < 1 for v in self.standalone_image_budget.values())):
            raise ValueError('Invalid standalone image budget')

    def to_dict(self):
        return {'policy': self.policy.to_dict(), 'scene_mode': deepcopy(self.scene_mode),
                'standalone_image_budget': deepcopy(self.standalone_image_budget)}
