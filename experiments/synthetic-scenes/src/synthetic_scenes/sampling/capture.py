"""Configurable capture augmentation policy sampling."""

from PIL import Image

from ..augmentation import _finite_nonnegative


def resolve_capture_policy(defaults, overrides=None, *, extent=False):
    """Resolve and validate capture settings for resize or a fixed geometric crop."""
    from copy import deepcopy
    settings = {} if overrides is None else overrides
    if not isinstance(defaults, dict) or not isinstance(settings, dict) or settings.keys() - defaults.keys():
        raise ValueError("Unknown capture policy setting")
    policy = deepcopy(defaults | settings)
    required = {"resize_range", "brightness_range", "contrast_range", "blur_choices",
                "jpeg_quality_choices", "resampling"}
    if set(policy) != required:
        raise ValueError('Capture policy must contain exactly the supported settings')
    for name in ("resize_range", "brightness_range", "contrast_range", "blur_choices"):
        values = policy[name]
        if (not isinstance(values, (tuple, list)) or not values
                or any(not _finite_nonnegative(v) for v in values)):
            raise ValueError(f"Invalid capture {name}")
        if name.endswith("_range") and (len(values) != 2 or values[1] < values[0]):
            raise ValueError(f"Invalid capture {name}")
    if policy["resize_range"][0] <= 0 or (extent and tuple(policy["resize_range"]) != (1., 1.)):
        raise ValueError("Invalid resize factor for spatial transform")
    jpeg = policy["jpeg_quality_choices"]
    if not isinstance(jpeg, (tuple, list)) or not jpeg or any(
            q is not None and (type(q) is not int or not 1 <= q <= 100) for q in jpeg):
        raise ValueError("Invalid JPEG quality choices")
    methods = policy["resampling"]
    allowed = ("NEAREST", "BILINEAR", "BICUBIC") if extent else Image.Resampling.__members__
    if (not isinstance(methods, (tuple, list)) or not methods
            or any(type(m) is not str or m not in allowed for m in methods)):
        raise ValueError("Unsupported capture resampling method")
    return policy


def sample_capture(rng, policy):
    """Draw from a resolved policy; repeated choices express their relative weights."""
    def draw_range(bounds):
        return bounds[0] if bounds[0] == bounds[1] else rng.uniform(*bounds)

    def draw_choice(values):
        return values[0] if len(values) == 1 else rng.choice(values)

    return {"resize_factor": draw_range(policy["resize_range"]),
            "resampling": Image.Resampling[draw_choice(policy["resampling"])],
            "blur": draw_choice(policy["blur_choices"]),
            "brightness": draw_range(policy["brightness_range"]),
            "contrast": draw_range(policy["contrast_range"]),
            "jpeg_quality": draw_choice(policy["jpeg_quality_choices"])}
