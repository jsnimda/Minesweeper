"""Shared explicit mine colors and existing conventional body references."""

from .colors import mix_rgb
from .defaults import (
    CLASSIC_MINE_BODY, CONVENTIONAL_MINE_COLORS, FLOWER_MINE_BODY,
    GOOGLE_MINE_BODY, METAL_MINE_BODY, MICROSOFT_MINE_BODY, SHADED_MINE_REFERENCE_BODY,
)


MINE_DECORATIVE_MIX = 0.40
FLOWER_PETAL_EDGE_MIX = 0.22



def shaded_mine_colors(body: str | None) -> tuple[str, tuple[str, str, str, str]]:
    """Shift the silver-blue reference palette by the configured body color."""
    reference_body = SHADED_MINE_REFERENCE_BODY
    references = ('#65717e', '#c9d5df', reference_body, '#475564', '#252f3a')
    if body is None:
        return references[0], references[1:]
    reference = bytes.fromhex(reference_body[1:])
    selected = bytes.fromhex(body.lstrip('#'))
    offsets = [value - original for value, original in zip(selected, reference)]
    def shifted(value):
        channels = bytes.fromhex(value[1:])
        return '#' + bytes(max(0, min(255, channel + offset))
                           for channel, offset in zip(channels, offsets)).hex()
    colors = tuple(shifted(value) for value in references)
    return colors[0], colors[1:]


def flower_petal_edge(body: str) -> str:
    return mix_rgb(body, '#000000', FLOWER_PETAL_EDGE_MIX)
