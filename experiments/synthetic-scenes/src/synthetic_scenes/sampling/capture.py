"""Sample parameters for the existing capture augmentation functions."""
from synthetic_scenes.sampling.policies.capture import CapturePolicy
from synthetic_scenes.sampling.utils import choose


def _choose_method(rng, weights):
    return choose(rng, {method: weight for method, weight in weights.items() if weight > 0})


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

    factor = draw_range(policy.resize_range) if rng.random() < policy.resize_probability else 1.0
    method = _choose_method(rng, policy.downsampling_weights if factor < 1 else policy.upsampling_weights)
    parameters = {
        "resize_factor": factor,
        "resampling": method,
        "blur": draw(policy.blur_weights),
        "brightness": draw_range(policy.brightness_range),
        "contrast": draw_range(policy.contrast_range),
        "jpeg_quality": draw(policy.jpeg_quality_weights),
    }
    return {"parameters": parameters, "metadata": dict(parameters)}


def resolve_downsampling(rng, method, *, scale, downsampling_weights):
    """Redraw only when the deferred resize reduces the source."""
    if scale < 1:
        return _choose_method(rng, downsampling_weights)
    return method
