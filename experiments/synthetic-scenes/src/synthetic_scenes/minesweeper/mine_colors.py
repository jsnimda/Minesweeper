"""Shared explicit mine colors and existing conventional body references."""

from .color_sampling import contrast_ratio, mix_rgb


MINE_DECORATIVE_MIX = 0.40
SHADED_MINE_LIGHT_MIX = 0.20
SHADED_MINE_DARK_MIX = 0.20
FLOWER_PETAL_EDGE_MIX = 0.22
LEGACY_METAL_SPIKE_MIX = 0.25
LEGACY_METAL_LIGHT_MIX = 0.65
LEGACY_METAL_DARK_MIX = 0.45

CLASSIC_MINE_BODY = '#202020'
MICROSOFT_MINE_BODY = '#49515b'
GOOGLE_MINE_BODY = '#414141'
METAL_MINE_BODY = '#a0a8ae'
FLOWER_MINE_BODY = '#ffffff'
NAVAL_MINE_BODY = '#222222'
ROUNDED_MINE_BODY = '#26313A'
OUTLINE_MINE_BODY = '#333333'
CONVENTIONAL_MINE_COLORS = (
    CLASSIC_MINE_BODY, MICROSOFT_MINE_BODY, GOOGLE_MINE_BODY, METAL_MINE_BODY,
    FLOWER_MINE_BODY, NAVAL_MINE_BODY, ROUNDED_MINE_BODY, OUTLINE_MINE_BODY,
)


def mine_decorative_color(body: str) -> str:
    """Mix toward the higher-contrast extreme; equal contrast selects black."""
    target = '#000000' if contrast_ratio(body, '#000000') >= contrast_ratio(body, '#ffffff') else '#ffffff'
    return mix_rgb(body, target, MINE_DECORATIVE_MIX)


def shaded_mine_colors(body: str) -> tuple[str, str, str]:
    return mix_rgb(body, '#ffffff', SHADED_MINE_LIGHT_MIX), body, mix_rgb(body, '#000000', SHADED_MINE_DARK_MIX)


def flower_petal_edge(body: str) -> str:
    return mix_rgb(body, '#000000', FLOWER_PETAL_EDGE_MIX)


def legacy_metal_colors(body: str) -> tuple[str, tuple[str, str, str]]:
    return (mix_rgb(body, '#000000', LEGACY_METAL_SPIKE_MIX),
            (mix_rgb(body, '#ffffff', LEGACY_METAL_LIGHT_MIX), body,
             mix_rgb(body, '#000000', LEGACY_METAL_DARK_MIX)))
