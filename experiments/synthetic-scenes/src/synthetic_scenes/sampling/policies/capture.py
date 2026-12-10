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
    # An explicit single distribution remains a legacy/custom undirected policy.
    # Omitted weights select the new directional defaults.
    resampling_weights: dict | None = None
    blur_weights: dict = field(default_factory=lambda: dict(defaults.BLUR_WEIGHTS))
    jpeg_quality_weights: dict = field(default_factory=lambda: dict(defaults.JPEG_QUALITY_WEIGHTS))
    brightness_range: tuple = defaults.BRIGHTNESS_RANGE
    contrast_range: tuple = defaults.CONTRAST_RANGE
    downsampling_weights: dict | None = None
    upsampling_weights: dict | None = None

    def __post_init__(self):
        _number(self.resize_probability, "resize_probability", 0, 1)
        for name in ("resize_range", "brightness_range", "contrast_range"):
            bounds = _finite_range(getattr(self, name), name)
            if bounds[0] < 0 or (name == "resize_range" and bounds[0] == 0):
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, bounds)
        if self.resampling_weights is not None:
            if self.upsampling_weights is not None or self.downsampling_weights is not None:
                raise ValueError("Legacy resampling_weights cannot be combined with directional weights")
            names = ["resampling_weights"]
        else:
            if self.upsampling_weights is None:
                object.__setattr__(self, "upsampling_weights", defaults.UPSAMPLING_WEIGHTS)
            if self.downsampling_weights is None:
                object.__setattr__(self, "downsampling_weights", defaults.DOWNSAMPLING_WEIGHTS)
            names = ["upsampling_weights", "downsampling_weights"]
        names += ["blur_weights", "jpeg_quality_weights"]
        for name in names:
            weights = dict(getattr(self, name))
            validate_weights(weights, set(weights), name)
            object.__setattr__(self, name, weights)
        for weights in (self.resampling_weights, self.upsampling_weights, self.downsampling_weights):
            if weights is not None and any(type(method) is not str or method not in Image.Resampling.__members__ for method in weights):
                raise ValueError("Unsupported capture resampling method")
        if self.downsampling_weights is not None and self.downsampling_weights.get("NEAREST", 0) > 0:
            raise ValueError("Nearest-neighbor downsampling is not supported by directional policies")
        if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in self.blur_weights):
            raise ValueError("Invalid blur choice")
        if any(value is not None and (type(value) is not int or not 1 <= value <= 100) for value in self.jpeg_quality_weights):
            raise ValueError("Invalid JPEG quality choice")

    def validate_extent(self):
        """Reject settings incompatible with a fixed-extent spatial transform."""
        if self.resize_probability != 0 and self.resize_range != (1.0, 1.0):
            raise ValueError("Fixed extent requires a resize factor of 1")
        if not set(self.upsampling_weights or self.resampling_weights) <= {"NEAREST", "BILINEAR", "BICUBIC"}:
            raise ValueError("Unsupported fixed-extent resampling method")

    def to_dict(self):
        result = {"resize_probability": self.resize_probability,
                "resize_range": list(self.resize_range),
                "blur_weights": [[key, value] for key, value in self.blur_weights.items()],
                "jpeg_quality_weights": [[key, value] for key, value in self.jpeg_quality_weights.items()],
                "brightness_range": list(self.brightness_range),
                "contrast_range": list(self.contrast_range)}
        if self.resampling_weights is not None:
            result["resampling_weights"] = dict(self.resampling_weights)
        else:
            result["upsampling_weights"] = dict(self.upsampling_weights)
            result["downsampling_weights"] = dict(self.downsampling_weights)
        return result

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        weight_names = ("resampling_weights",) if "resampling_weights" in data else ("upsampling_weights", "downsampling_weights")
        for name in ("resize_probability", *weight_names):
            if name not in data:
                raise ValueError(f"Incomplete capture policy: missing {name}")
        for name in ("blur_weights", "jpeg_quality_weights"):
            data[name] = dict(data[name])
        return cls(**data)
