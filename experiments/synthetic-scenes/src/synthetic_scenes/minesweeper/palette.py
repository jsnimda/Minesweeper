"""Explicit, board-wide RGB overrides for the procedural Minesweeper styles."""

from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictStr


RGB = Annotated[StrictStr, Field(pattern=r'^#[0-9a-fA-F]{6}$'), AfterValidator(str.lower)]


class BoardPalette(BaseModel):
    """Board-wide primary surfaces and optional symbol color overrides."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    covered: RGB
    revealed: RGB
    question_mark: RGB | None = None
    flag_fill: RGB | None = None
    flag_ink: RGB | None = None
    mine_body: RGB | None = None
    exploded_fill: RGB | None = None
    wrong_flag_cross: RGB | None = None

    def validate_style(self, style: str) -> None:
        if style not in ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'):
            raise ValueError(f'Unknown style: {style}')

    def symbol_overrides(self) -> dict[str, str]:
        return self.model_dump(
            include={'question_mark', 'flag_fill', 'flag_ink', 'mine_body', 'exploded_fill', 'wrong_flag_cross'},
            exclude_none=True,
        )
