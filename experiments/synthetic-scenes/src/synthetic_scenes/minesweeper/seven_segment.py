"""Measurement and polygon geometry for Classic seven-segment displays."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SevenSegmentGeometry:
    """Relative dimensions of one display; shared by all its characters."""

    width_ratio: float = 0.52
    thickness_ratio: float = 0.27
    gap_ratio: float = 0.018
    character_spacing: float = 0.23
    slant_degrees: float = 0.0

    def __post_init__(self):
        for name, lower, upper in (
            ("width_ratio", 0.40, 0.70),
            ("thickness_ratio", 0.16, 0.32),
            ("gap_ratio", 0.005, 0.025),
            ("character_spacing", 0.10, 0.40),
            ("slant_degrees", -5.0, 15.0),
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not lower <= value <= upper:
                raise ValueError(f"{name} must be a number in [{lower}, {upper}]")


DEFAULT_SEVEN_SEGMENT_GEOMETRY = SevenSegmentGeometry()
COLON_WIDTH_RATIO = 0.4

SEGMENT_ACTIVE = {
    "0": "012345", "1": "12", "2": "01643", "3": "01236",
    "4": "5612", "5": "05623", "6": "056432", "7": "012",
    "8": "0123456", "9": "012356", "-": "6", ":": "01",
}


def _slant_extent(height, geometry):
    return abs(math.tan(math.radians(geometry.slant_degrees))) * height


def _slant_segments(segments, y, height, geometry):
    if geometry.slant_degrees == 0:
        return segments
    shear = math.tan(math.radians(geometry.slant_degrees))
    # Keep the transformed character inside its widened, axis-aligned slot.
    offset = max(0.0, -shear * height)
    return [
        [(px + (y + height - py) * shear + offset, py) for px, py in points]
        for points in segments
    ]


def display_geometry(height, slots, zoom=1.0, *, geometry=DEFAULT_SEVEN_SEGMENT_GEOMETRY):
    """Measure the bordered display for a slot count or exact transcription.

    Integer counts retain the native equal-width measurement convention.
    A colon occupies a narrower slot; every slot reserves its own shear extent.
    """
    if not isinstance(geometry, SevenSegmentGeometry):
        raise TypeError("Expected SevenSegmentGeometry")
    if type(slots) is str and slots and all(c in SEGMENT_ACTIVE for c in slots):
        count, colons = len(slots), slots.count(":")
    elif type(slots) is int and slots > 0:
        count, colons = slots, 0
    else:
        raise ValueError("Expected a positive slot count or nonempty numeric text")
    if not math.isfinite(zoom) or zoom <= 0:
        raise ValueError("zoom must be positive and finite")
    border = 1.5 * zoom
    if not math.isfinite(height) or height <= 2 * border:
        raise ValueError("Display height must exceed its two borders")
    digit_height = (height - 2 * border) / 1.08
    digit_width = digit_height * geometry.width_ratio
    padding = digit_height * .04
    group_width = digit_width * (count + geometry.character_spacing * (count - 1))
    group_width -= colons * digit_width * (1 - COLON_WIDTH_RATIO)
    group_width += count * _slant_extent(digit_height, geometry)
    return border, digit_height, digit_width, padding, group_width


def display_width(height, slots, zoom=1.0, *, geometry=DEFAULT_SEVEN_SEGMENT_GEOMETRY):
    border, _, _, padding, group_width = display_geometry(height, slots, zoom, geometry=geometry)
    return 2 * (border + padding) + group_width


def character_slots(text, x, y, width, height, geometry=DEFAULT_SEVEN_SEGMENT_GEOMETRY):
    """Allocate non-overlapping slots, retaining native character placement."""
    extra = _slant_extent(height, geometry)
    colons = 0
    for index, character in enumerate(text):
        if character not in SEGMENT_ACTIVE:
            raise ValueError(f"Unsupported seven-segment character: {character!r}")
        left = x + index * width * (1 + geometry.character_spacing)
        left += index * extra - colons * width * (1 - COLON_WIDTH_RATIO)
        base_width = width * COLON_WIDTH_RATIO if character == ":" else width
        yield (left, y, left + base_width + extra, y + height), base_width
        colons += character == ":"


def digit_segments(x, y, width, height, geometry=DEFAULT_SEVEN_SEGMENT_GEOMETRY):
    """Seven non-overlapping polygons separated by a uniform diagonal gap."""
    thickness = geometry.thickness_ratio * width
    gap = geometry.gap_ratio * height
    half_gap = gap / 2
    middle = y + height / 2
    right = x + width
    bottom = y + height
    # Offset diagonal joins by gap/sqrt(2), giving the same perpendicular
    # separation as the horizontal joins around the middle segment.
    diagonal = gap / 2 ** .5
    t = thickness
    half_t = t / 2
    # The middle bar has the same thickness as the outer bars. Its
    # shallower end bevels (slope 1/2) meet matching vertical-bar ends.
    # Inset the tips so both the diagonal and vertical joins have gap
    # as their perpendicular separation.
    middle_inset = gap * (5 ** .5 - 1)
    segments = [
        [(x + diagonal, y), (right - diagonal, y),
         (right - t - diagonal, y + t), (x + t + diagonal, y + t)],
        [(right, y + diagonal), (right, middle - half_gap),
         (right - t, middle - half_gap - half_t),
         (right - t, y + t + diagonal)],
        [(right, middle + half_gap), (right, bottom - diagonal),
         (right - t, bottom - t - diagonal),
         (right - t, middle + half_gap + half_t)],
        [(x + t + diagonal, bottom - t), (right - t - diagonal, bottom - t),
         (right - diagonal, bottom), (x + diagonal, bottom)],
        [(x, middle + half_gap), (x + t, middle + half_gap + half_t),
         (x + t, bottom - t - diagonal), (x, bottom - diagonal)],
        [(x, y + diagonal), (x + t, y + t + diagonal),
         (x + t, middle - half_gap - half_t), (x, middle - half_gap)],
        [(x + middle_inset, middle), (x + t + middle_inset, middle - half_t),
         (right - t - middle_inset, middle - half_t), (right - middle_inset, middle),
         (right - t - middle_inset, middle + half_t), (x + t + middle_inset, middle + half_t)],
    ]

    return _slant_segments(segments, y, height, geometry)



def character_segments(character, x, y, width, height, geometry=DEFAULT_SEVEN_SEGMENT_GEOMETRY):
    """Use the same beveled digits and two simple square colon dots."""
    if character not in SEGMENT_ACTIVE:
        raise ValueError(f"Unsupported seven-segment character: {character!r}")
    if character != ":":
        return digit_segments(x, y, width, height, geometry)
    # width is the allocated, unsheared colon width, not the digit width.
    thickness = geometry.thickness_ratio * width / COLON_WIDTH_RATIO
    left = x + (width - thickness) / 2
    right = left + thickness
    segments = []
    for center in (.30, .70):
        top = y + center * height - thickness / 2
        bottom = top + thickness
        segments.append([(left, top), (right, top), (right, bottom), (left, bottom)])
    return _slant_segments(segments, y, height, geometry)
