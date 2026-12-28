"""Compose appearance samplers into renderer fields and sampling provenance."""

from random import Random

from synthetic_scenes.sampling.appearance.color import sample_color_palette
from synthetic_scenes.sampling.appearance.cross import sample_crosses
from synthetic_scenes.sampling.appearance.flag import sample_flag
from synthetic_scenes.sampling.appearance.font import sample_font
from synthetic_scenes.sampling.appearance.mine import sample_mine
from synthetic_scenes.sampling.appearance.padding import sample_padding
from synthetic_scenes.sampling.appearance.style import sample_style
from synthetic_scenes.sampling.appearance.surface import sample_surface
from synthetic_scenes.sampling.policies.appearance.policy import AppearancePolicy
from synthetic_scenes.sampling.utils import choose


def _hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def sample_appearance(rng: Random, *, split, faces=None, policy: AppearancePolicy):
    """Return ``appearance`` renderer fields and JSON-serializable ``metadata``.

    ``faces`` optionally overrides local family-to-supported-bold resolution. Cell size and
    zoom are runtime inputs and should be added to the appearance by the caller.
    """
    if not isinstance(rng, Random):
        raise TypeError("rng must be a random.Random instance")
    if not isinstance(policy, AppearancePolicy):
        raise TypeError("policy must be an AppearancePolicy")
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split}")

    selection = sample_style(rng, policy=policy.style)
    mode, style = selection["mode"], selection["style"]
    appearance = {"style": style}
    if "theme" in selection:
        appearance["theme"] = selection["theme"]
    metadata = {"appearance_mode": mode, "color_mode": None, "colorfulness": None}
    if mode == "mixed":
        appearance.update(sample_surface(rng, style=style, mode=mode, policy=policy.surface))
        # Derive a separate stream before palette sampling consumes a variable
        # number of draws. Preserve the existing stream for other appearance fields.
        cross_rng = Random()
        cross_rng.setstate(rng.getstate())
        cross_rng.seed(cross_rng.getrandbits(128))
        appearance.update(sample_crosses(cross_rng, policy=policy.cross))
        color_mode = choose(rng, policy.color.color_mode_weights)
        palette = sample_color_palette(rng=rng, style=style, mode=color_mode, policy=policy.color)
        colors = palette.colors
        appearance["region_background"] = _hex(colors["background"][0])
        appearance["palette_override"] = {
            role: _hex(colors[role][0]) for role in (
                "covered", "revealed", "flag_fill", "flag_ink", "mine_body",
                "starting_marker", "question_mark", "exploded_fill", "wrong_flag_cross",
            )
        }
        appearance["digit_palette"] = [_hex(rgb) for rgb in colors["digit"]]
        metadata.update(color_mode=color_mode, colorfulness=palette.colorfulness)
        appearance.update(sample_font(rng, mode=mode, split=split, faces=faces, policy=policy.font))
        appearance.update(sample_flag(rng, style=style, mode=mode, policy=policy.flag))
    appearance.update(sample_mine(rng, style=style, mode=mode, policy=policy.mine))
    if mode == "mixed":
        appearance.update(sample_padding(rng, style=style, mode=mode, policy=policy.padding))
    return {"appearance": appearance, "metadata": metadata}
