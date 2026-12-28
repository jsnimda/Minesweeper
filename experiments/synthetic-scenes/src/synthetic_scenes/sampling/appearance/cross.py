from synthetic_scenes.sampling.policies.appearance.cross import CrossPolicy
from synthetic_scenes.sampling.utils import choose


def sample_crosses(rng, *, policy: CrossPolicy):
    values = {"min_cross_stroke_width": policy.min_cross_stroke_width}
    for role in ("starting_marker", "wrong_flag"):
        for parameter in ("span", "thickness"):
            name = f"{role}_{parameter}"
            values[name] = rng.uniform(*getattr(policy, name + "_range"))
        values[f"{role}_cap"] = choose(rng, policy.cross_cap_weights)
    return values
