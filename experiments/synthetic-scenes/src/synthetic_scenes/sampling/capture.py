"""Sample parameters for the existing capture augmentation functions."""
from PIL import Image

from synthetic_scenes.sampling.policies.capture import CapturePolicy
from synthetic_scenes.sampling.utils import choose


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

    # Preserve the random draw order for legacy saved policies. For a directional
    # policy, choose after the resize factor is known.
    if policy.downsampling_weights is None:
        method = choose(rng, policy.resampling_weights)
    factor = draw_range(policy.resize_range) if rng.random() < policy.resize_probability else 1.0
    if policy.downsampling_weights is not None:
        method = choose(rng, policy.downsampling_weights if factor < 1 else policy.upsampling_weights)
    parameters = {
        "resize_factor": factor,
        "resampling": Image.Resampling[method],
        "blur": draw(policy.blur_weights),
        "brightness": draw_range(policy.brightness_range),
        "contrast": draw_range(policy.contrast_range),
        "jpeg_quality": draw(policy.jpeg_quality_weights),
    }
    return {"parameters": parameters, "metadata": {**parameters, "resampling": method}}


def resolve_downsampling(rng, method, *, scale, downsampling_weights):
    """Resolve a deferred resize, retaining the initial draw for other directions.

    Cell and geometry generation initially sample capture at scale one, then
    determine the actual resize later. Legacy policies retain that initial draw.
    """
    if scale < 1 and downsampling_weights is not None:
        return Image.Resampling[choose(rng, downsampling_weights)]
    return method
