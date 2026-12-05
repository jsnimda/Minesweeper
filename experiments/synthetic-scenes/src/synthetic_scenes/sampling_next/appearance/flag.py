"""Sample flag overrides."""
from synthetic_scenes.sampling_next.constants.appearance.style import BOARD_STYLE_WEIGHTS
from synthetic_scenes.sampling_next.policies.appearance.flag import FlagPolicy
from synthetic_scenes.sampling_next.utils import choose


def sample_flag(rng, *, style, mode, policy: FlagPolicy):
    """Return renderer-compatible flag overrides for the selected appearance."""
    if style not in BOARD_STYLE_WEIGHTS:
        raise ValueError(f"Unknown board style: {style}")
    if mode not in ("default", "mixed"):
        raise ValueError(f"Unknown appearance mode: {mode}")
    if mode == "default" or rng.random() >= policy.independent_flag_probability:
        return {}
    values = {"flag_design": choose(rng, policy.flag_design_weights)}
    if rng.random() < policy.flag_distortion_probability:
        values["flag_sx"] = rng.uniform(*policy.flag_sx_range)
        values["flag_sy"] = rng.uniform(*policy.flag_sy_range)
    if rng.random() < policy.flag_displacement_probability:
        values["flag_dx"] = rng.uniform(*policy.flag_dx_range)
        values["flag_dy"] = rng.uniform(*policy.flag_dy_range)
    values["flag_scale"] = rng.uniform(*policy.flag_scale_range)
    values["flag_flip"] = rng.random() < policy.flag_flip_probability
    if rng.random() < policy.flag_rotation_probability:
        values["flag_rotation"] = rng.uniform(*policy.flag_rotation_range)
    bases = policy.flag_base_weights if values["flag_design"] == "classic" else policy.modern_flag_base_weights
    values["flag_base"] = choose(rng, bases)
    return values
