"""Simple optional numeric control appearance, independent of board appearance."""
from collections.abc import Mapping
from dataclasses import dataclass

from ..color.hex import hex_contrast_ratio, mix_rgb
from .numeric_typography import NumericTypography
from .seven_segment import SevenSegmentGeometry


@dataclass(frozen=True)
class NumericAppearance:
    foreground: str
    background: str
    padding_x: float = 0.0
    padding_y: float = 0.0
    border: bool = False
    inactive_visibility: float = 0.0
    geometry: SevenSegmentGeometry | None = None
    typography: NumericTypography | None = None

    def __post_init__(self):
        if hex_contrast_ratio(self.foreground, self.background) < 4.5:
            raise ValueError("Numeric foreground/background contrast must be at least 4.5")
        for name, upper in (("padding_x", 4.0), ("padding_y", 4.0), ("inactive_visibility", 0.4)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value <= upper:
                raise ValueError(f"Invalid numeric {name}")
        if type(self.border) is not bool:
            raise ValueError("Numeric border must be a boolean")
        for name, cls in (("geometry", SevenSegmentGeometry), ("typography", NumericTypography)):
            value = getattr(self, name)
            if isinstance(value, Mapping):
                value = cls(**value)
                object.__setattr__(self, name, value)
            if value is not None and not isinstance(value, cls):
                raise ValueError(f"Invalid numeric {name}")
        if self.geometry is not None and self.typography is not None:
            raise ValueError("Numeric geometry and typography are mutually exclusive")

    @property
    def inactive_color(self):
        return mix_rgb(self.background, self.foreground, self.inactive_visibility)


def resolve_numeric_appearance(value, style):
    if value is None:
        return None
    if isinstance(value, Mapping):
        value = NumericAppearance(**value)
    if not isinstance(value, NumericAppearance):
        raise ValueError("Expected NumericAppearance")
    if style == "classic" and value.typography is not None:
        raise ValueError("Classic uses seven-segment geometry")
    if style != "classic" and (value.geometry is not None or value.inactive_visibility != 0):
        raise ValueError("Only Classic uses seven-segment geometry and inactive segments")
    return value


def container_insets(appearance, zoom):
    """Extra logical UI padding and an optional one-zoom-pixel border."""
    if appearance is None:
        return 0, 0
    border = max(1, round(zoom)) if appearance.border else 0
    return round(appearance.padding_x * zoom) + border, round(appearance.padding_y * zoom) + border


def draw_container(canvas, box, appearance, zoom):
    """Paint a simple container and return the original-sized content rectangle."""
    if appearance is None:
        return box
    from .drawing import rect

    x, y, right, bottom = box
    px, py = container_insets(appearance, zoom)
    border = max(1, round(zoom)) if appearance.border else 0
    if border:
        rect(canvas, x, y, right - x, bottom - y, appearance.foreground)
    rect(canvas, x + border, y + border, right - x - 2 * border,
         bottom - y - 2 * border, appearance.background)
    return x + px, y + py, right - px, bottom - py
