"""Sample game-region padding overrides."""
from synthetic_scenes.sampling_next.constants.appearance.padding import PADDING_ENABLED_STYLES
from synthetic_scenes.sampling_next.policies.appearance.padding import PaddingPolicy


def sample_padding(rng, *, style, mode, policy: PaddingPolicy):
    """Return a custom padding scale only when variation is selected."""
    if mode not in ("default", "mixed"):
        raise ValueError(f"Unknown appearance mode: {mode}")
    if mode == "default" or style not in PADDING_ENABLED_STYLES:
        return {}
    if rng.random() >= policy.padding_variation_probability:
        return {}
    return {"region_padding_scale": rng.uniform(*policy.region_padding_scale_range)}
