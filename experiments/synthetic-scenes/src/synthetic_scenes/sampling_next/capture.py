"""Sample parameters for the existing capture augmentation functions."""
from PIL import Image

from synthetic_scenes.sampling_next.policies.capture import CapturePolicy
from synthetic_scenes.sampling_next.utils import choose


def sample_capture(rng, *, policy: CapturePolicy, extent=False):
    """Return augmentation keyword arguments and JSON-serializable provenance.

    Set ``extent`` for a fixed-extent transformation to validate its restrictions.
    """
    if type(extent) is not bool:
        raise ValueError("extent must be a boolean")
    if extent:
        policy.validate_extent()

    def draw_range(bounds):
        return bounds[0] if bounds[0] == bounds[1] else rng.uniform(*bounds)

    def draw(weights):
        return choose(rng, weights, keys=tuple(weights))

    method = draw(policy.resampling_weights)
    parameters = {"resize_factor": draw_range(policy.resize_range),
                  "resampling": Image.Resampling[method],
                  "blur": draw(policy.blur_weights),
                  "brightness": draw_range(policy.brightness_range),
                  "contrast": draw_range(policy.contrast_range),
                  "jpeg_quality": draw(policy.jpeg_quality_weights)}
    return {"parameters": parameters, "metadata": {**parameters, "resampling": method}}
