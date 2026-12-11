"""Sample font overrides using local face availability."""
from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
from synthetic_scenes.sampling.constants.appearance.font import FONT_POOL_ELIGIBILITY
from synthetic_scenes.sampling.policies.appearance.font import FontPolicy
from synthetic_scenes.sampling.utils import choose


_SPLITS = {"train": "training", "val": "validation", "test": "test"}


def local_typeface_for(family, bold):
    """Resolve actual faces only when no prepared face inventory is supplied."""
    from synthetic_scenes.minesweeper.fonts import local_typeface_for as resolve

    return resolve(family, bold)


def sample_font(rng, *, mode, split, faces=None, policy: FontPolicy):
    """Sample overrides using local faces or an explicit supported-weight mapping."""
    if mode not in ("default", "mixed"):
        raise ValueError(f"Unknown appearance mode: {mode}")
    if split not in _SPLITS:
        raise ValueError(f"Unknown split: {split}")
    if mode == "default":
        return {}
    family, bold = sample_font_face(rng, split=split, faces=faces, policy=policy)
    values = {"font_family": family, "bold": bold, "font_scale": rng.uniform(*policy.font_scale_range)}
    for gate, axes in (("distortion", ("sx", "sy")), ("displacement", ("dx", "dy"))):
        if rng.random() < getattr(policy, f"font_{gate}_probability"):
            for axis in axes:
                key = f"font_{axis}"
                values[key] = rng.uniform(*getattr(policy, key + "_range"))
    return values


def sample_font_face(rng, *, split, faces=None, policy: FontPolicy):
    """Select a supported local family and weight using the existing split policy."""
    if split not in _SPLITS:
        raise ValueError(f"Unknown split: {split}")
    category = choose(rng, policy.font_category_weights)
    families = tuple(name for pool in FONT_POOL_ELIGIBILITY[_SPLITS[split]]
                     for name in FONT_FAMILIES[pool].get(category, {}))
    if not families:
        raise ValueError(f"No eligible {category} fonts for {split}")
    family = rng.choice(families)
    if faces is None:
        weights = tuple(bold for bold in (False, True) if local_typeface_for(family, bold) is not None)
        if not weights:
            raise ValueError(f"No supported regular or bold face for {family}")
    else:
        try:
            weights = faces[family]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Missing prepared faces for {family}") from exc
    if (not isinstance(weights, (tuple, list)) or not weights
            or any(type(weight) is not bool for weight in weights)
            or len(set(weights)) != len(weights)):
        raise ValueError(f"Invalid supported weights for {family}")
    bold = weights[0] if len(weights) == 1 else rng.random() < policy.font_bold_probability
    return family, bold
