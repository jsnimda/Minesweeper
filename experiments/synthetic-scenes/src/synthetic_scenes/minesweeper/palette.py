"""Explicit, board-wide RGB overrides for the procedural Minesweeper styles."""

from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictStr


RGB = Annotated[StrictStr, Field(pattern=r'^#[0-9a-fA-F]{6}$'), AfterValidator(str.lower)]


class BoardPalette(BaseModel):
    """Override covered and revealed base colors and optional style paint roles.

    Colors are opaque sRGB #RRGGBB. Classic, Windows 7 and Microsoft accept
    per-surface edges; Classic also accepts a covered highlight, and Windows 7
    accepts lighting endpoints. Google accepts alternate parity colors and a
    covered boundary color. Microsoft accepts gradient rims, outlines, a gap
    background and a flag tile base.
    Unspecified paint roles use deterministic style derivations or unchanged
    symbol defaults. A mine body override colors Flower Garden petals while
    retaining the existing center. Explicit hues are never swapped or
    contrast-corrected. Existing digit_palette controls digits independently.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    covered: RGB
    revealed: RGB
    covered_highlight: RGB | None = None
    covered_dark: RGB | None = None
    covered_light: RGB | None = None
    revealed_dark: RGB | None = None
    revealed_light: RGB | None = None
    covered_rim: RGB | None = None
    revealed_rim: RGB | None = None
    flag_rim: RGB | None = None
    flag_edge: RGB | None = None
    covered_edge: RGB | None = None
    revealed_edge: RGB | None = None
    covered_alt: RGB | None = None
    revealed_alt: RGB | None = None
    boundary: RGB | None = None
    gap_background: RGB | None = None
    flag_surface: RGB | None = None
    question_mark: RGB | None = None
    flag_fill: RGB | None = None
    flag_ink: RGB | None = None
    mine_body: RGB | None = None
    exploded_fill: RGB | None = None
    wrong_flag_cross: RGB | None = None

    def validate_style(self, style: str) -> None:
        if style == 'google':
            unused = ('covered_edge', 'revealed_edge', 'gap_background', 'flag_surface')
        elif style == 'microsoft':
            unused = ('covered_alt', 'revealed_alt', 'boundary')
        elif style == 'rounded':
            unused = ('covered_edge', 'revealed_edge', 'covered_alt', 'revealed_alt', 'boundary', 'flag_surface')
        elif style in ('classic', 'windows7', 'flat'):
            unused = ('covered_alt', 'revealed_alt', 'boundary', 'gap_background', 'flag_surface')
        else:
            raise ValueError(f'Unknown style: {style}')
        if style != 'classic':
            unused = (*unused, 'covered_highlight')
        if style != 'windows7':
            unused = (*unused, 'covered_dark', 'covered_light', 'revealed_dark', 'revealed_light')
        if style != 'microsoft':
            unused = (*unused, 'covered_rim', 'revealed_rim', 'flag_rim', 'flag_edge')
        unsupported = [name for name in unused if getattr(self, name) is not None]
        if unsupported:
            raise ValueError(f'Unsupported palette overrides for {style}: {", ".join(unsupported)}')

    def symbol_overrides(self) -> dict[str, str]:
        return self.model_dump(
            include={'question_mark', 'flag_fill', 'flag_ink', 'mine_body', 'exploded_fill', 'wrong_flag_cross'},
            exclude_none=True,
        )
