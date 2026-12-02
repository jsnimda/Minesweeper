"""Explicit, board-wide RGB overrides for the procedural Minesweeper styles."""

from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictStr, model_validator


RGB = Annotated[StrictStr, Field(pattern=r'^#[0-9a-fA-F]{6}$'), AfterValidator(str.lower)]


class BoardPalette(BaseModel):
    """A paired primary surface override and/or independent symbol colors."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    covered: RGB | None = None
    revealed: RGB | None = None
    question_mark: RGB | None = None
    flag_fill: RGB | None = None
    flag_ink: RGB | None = None
    mine_body: RGB | None = None
    exploded_fill: RGB | None = None
    wrong_flag_cross: RGB | None = None

    @model_validator(mode='after')
    def check_primary_pair(self):
        supplied = self.model_fields_set
        if ('covered' in supplied) != ('revealed' in supplied):
            raise ValueError('covered and revealed must be supplied together')
        if (self.covered is None) != (self.revealed is None):
            raise ValueError('covered and revealed must both be RGB colors or both absent')
        if self.covered is None and not self.symbol_overrides():
            raise ValueError('palette override must contain surface or symbol colors')
        return self

    @property
    def has_surfaces(self) -> bool:
        return self.covered is not None

    def validate_style(self, style: str) -> None:
        if style not in ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'):
            raise ValueError(f'Unknown style: {style}')

    def symbol_overrides(self) -> dict[str, str]:
        return self.model_dump(
            include={'question_mark', 'flag_fill', 'flag_ink', 'mine_body', 'exploded_fill', 'wrong_flag_cross'},
            exclude_none=True,
        )
