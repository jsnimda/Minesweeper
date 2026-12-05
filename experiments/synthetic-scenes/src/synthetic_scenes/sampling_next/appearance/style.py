"""Sample appearance mode, board style, and native theme."""

from synthetic_scenes.sampling_next.policies.appearance.style import StylePolicy
from synthetic_scenes.sampling_next.utils import choose


def sample_style(rng, *, policy: StylePolicy):
    """Return independently sampled mode and style with a native theme."""
    mode = choose(rng, policy.appearance_mode_weights)
    style = choose(rng, policy.board_style_weights)
    theme = choose(rng, policy.windows7_theme_weights) if style == "windows7" else "default"
    return {"mode": mode, "style": style, "theme": theme}
