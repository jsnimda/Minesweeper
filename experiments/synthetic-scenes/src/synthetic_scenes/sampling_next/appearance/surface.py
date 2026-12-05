"""Sample style-specific surface overrides for Mixed appearances."""

from synthetic_scenes.sampling import choose
from synthetic_scenes.sampling_next.constants.appearance import surface as policy
from synthetic_scenes.sampling_next.constants.appearance.style import BOARD_STYLE_WEIGHTS


def sample_surface(rng, *, style, mode):
    """Return surface overrides; omitted fields retain renderer defaults."""
    if style not in BOARD_STYLE_WEIGHTS:
        raise ValueError(f"Unknown board style: {style}")
    if mode not in ("default", "mixed"):
        raise ValueError(f"Unknown appearance mode: {mode}")
    if mode == "default":
        return {}

    values = {}
    ratios = {
        "classic": ("bevel", "border"),
        "windows7": (),
        "microsoft": ("gap",),
        "google": ("boundary",),
        "flat": ("border",),
        "rounded": ("gap", "radius"),
    }[style]
    if style == "classic":
        values["classic_border_orientation"] = choose(rng, policy.CLASSIC_REVEALED_BORDER_WEIGHTS)
    elif style == "windows7":
        values["windows7_covered_shadow"] = rng.random() < policy.WINDOWS7_COVERED_SHADOW_PROBABILITY
        values["windows7_lighting_style"] = choose(rng, policy.WINDOWS7_LIGHTING_STYLE_WEIGHTS)
    elif style == "microsoft":
        values["microsoft_elevation"] = rng.random() < policy.MICROSOFT_ELEVATION_PROBABILITY
        if values["microsoft_elevation"]:
            ratios += ("elevation",)
    elif style == "google":
        values["google_boundary_mode"] = choose(rng, policy.GOOGLE_BOUNDARY_MODE_WEIGHTS)

    for ratio in ratios:
        name = f"{style}_{ratio}".upper()
        if rng.random() < getattr(policy, name + "_VARIATION_PROBABILITY"):
            field = "boundary_ratio" if name == "GOOGLE_BOUNDARY" else name.lower() + "_ratio"
            values[field] = rng.uniform(*getattr(policy, name + "_RATIO_RANGE"))
    return values
