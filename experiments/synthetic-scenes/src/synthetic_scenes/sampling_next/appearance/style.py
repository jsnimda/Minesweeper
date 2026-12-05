"""Sample appearance mode, board style, and native theme."""

from synthetic_scenes.sampling_next.policies.appearance.style import StylePolicy
from synthetic_scenes.sampling_next.utils import choose


def sample_style(rng, *, policy: StylePolicy):
    """Return mode and style, with a sampled Windows 7 theme when applicable."""
    mode = choose(rng, policy.appearance_mode_weights)
    style = choose(rng, policy.board_style_weights)
    selection = {"mode": mode, "style": style}
    if style == "windows7":
        selection["theme"] = choose(rng, policy.windows7_theme_weights)
    return selection
