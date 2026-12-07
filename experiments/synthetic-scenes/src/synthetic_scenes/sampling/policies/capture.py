"""Capture augmentation sampling policy."""
from dataclasses import dataclass, field
import math

from PIL import Image

from synthetic_scenes.sampling.constants import capture as defaults
from synthetic_scenes.sampling.policies.utils import _finite_range, _number
from synthetic_scenes.sampling.utils import validate_weights


@dataclass(frozen=True)
class CapturePolicy:
    resize_probability: float = defaults.RESIZE_PROBABILITY
    resize_range: tuple = defaults.RESIZE_RANGE
    resampling_weights: dict = field(default_factory=lambda: dict(defaults.RESAMPLING_WEIGHTS))
    blur_weights: dict = field(default_factory=lambda: dict(defaults.BLUR_WEIGHTS))
    jpeg_quality_weights: dict = field(default_factory=lambda: dict(defaults.JPEG_QUALITY_WEIGHTS))
    brightness_range: tuple = defaults.BRIGHTNESS_RANGE
    contrast_range: tuple = defaults.CONTRAST_RANGE

    def __post_init__(self):
        _number(self.resize_probability, "resize_probability", 0, 1)
        for name in ("resize_range", "brightness_range", "contrast_range"):
            bounds = _finite_range(getattr(self, name), name)
            if bounds[0] < 0 or (name == "resize_range" and bounds[0] == 0):
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, bounds)
        for name in ("resampling_weights", "blur_weights", "jpeg_quality_weights"):
            weights = dict(getattr(self, name))
            validate_weights(weights, set(weights), name)
            object.__setattr__(self, name, weights)
        if any(type(method) is not str or method not in Image.Resampling.__members__ for method in self.resampling_weights):
            raise ValueError("Unsupported capture resampling method")
        if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in self.blur_weights):
            raise ValueError("Invalid blur choice")
        if any(value is not None and (type(value) is not int or not 1 <= value <= 100) for value in self.jpeg_quality_weights):
            raise ValueError("Invalid JPEG quality choice")

    def validate_extent(self):
        """Reject settings incompatible with a fixed-extent spatial transform."""
        if self.resize_probability != 0 and self.resize_range != (1.0, 1.0):
            raise ValueError("Fixed extent requires a resize factor of 1")
        if not set(self.resampling_weights) <= {"NEAREST", "BILINEAR", "BICUBIC"}:
            raise ValueError("Unsupported fixed-extent resampling method")

    def to_dict(self):
        return {"resize_probability": self.resize_probability,
                "resize_range": list(self.resize_range),
                "resampling_weights": dict(self.resampling_weights),
                "blur_weights": [[key, value] for key, value in self.blur_weights.items()],
                "jpeg_quality_weights": [[key, value] for key, value in self.jpeg_quality_weights.items()],
                "brightness_range": list(self.brightness_range),
                "contrast_range": list(self.contrast_range)}

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if "resize_probability" not in data:
            raise ValueError("Incomplete capture policy: missing resize_probability")
        for name in ("blur_weights", "jpeg_quality_weights"):
            data[name] = dict(data[name])
        return cls(**data)
