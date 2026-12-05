"""Sample mine overrides."""
from synthetic_scenes.sampling_next.constants.appearance.style import BOARD_STYLE_WEIGHTS
from synthetic_scenes.sampling_next.policies.appearance.mine import MinePolicy
from synthetic_scenes.sampling_next.utils import choose


def sample_mine(rng, *, style, mode, policy: MinePolicy):
    """Return renderer-compatible mine overrides for the selected appearance."""
    if style not in BOARD_STYLE_WEIGHTS:
        raise ValueError(f"Unknown board style: {style}")
    if mode not in ("default", "mixed"):
        raise ValueError(f"Unknown appearance mode: {mode}")
    if mode == "default" or rng.random() >= policy.independent_mine_probability:
        return {"mine_variant": choose(rng, policy.windows7_mine_variant_weights)} if style == "windows7" else {}
    values = {"mine_design": choose(rng, policy.mine_design_weights)}
    if rng.random() < policy.mine_distortion_probability:
        values["mine_sx"] = rng.uniform(*policy.mine_sx_range)
        values["mine_sy"] = rng.uniform(*policy.mine_sy_range)
    if rng.random() < policy.mine_displacement_probability:
        values["mine_dx"] = rng.uniform(*policy.mine_dx_range)
        values["mine_dy"] = rng.uniform(*policy.mine_dy_range)
    values["mine_scale"] = rng.uniform(*policy.mine_scale_range)
    values["mine_flip"] = rng.random() < policy.mine_flip_probability
    if rng.random() < policy.mine_rotation_probability:
        values["mine_rotation"] = rng.uniform(*policy.mine_rotation_range)
    return values
