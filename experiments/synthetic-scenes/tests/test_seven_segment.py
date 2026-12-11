"""Pure geometry checks for the configurable Classic numeric display."""
from dataclasses import FrozenInstanceError
from itertools import combinations, product
import math

import pytest

from synthetic_scenes.minesweeper.seven_segment import (
    DEFAULT_SEVEN_SEGMENT_GEOMETRY,
    SevenSegmentGeometry,
    character_segments,
    character_slots,
    digit_segments,
    display_geometry,
    display_width,
)


@pytest.mark.parametrize("name,value", [
    ("width_ratio", .39), ("width_ratio", .71),
    ("thickness_ratio", .15), ("thickness_ratio", .33),
    ("gap_ratio", .004), ("gap_ratio", .026),
    ("character_spacing", .09), ("character_spacing", .41),
    ("slant_degrees", -6), ("slant_degrees", 16),
    ("slant_degrees", float("nan")), ("width_ratio", float("inf")),
    ("gap_ratio", "0.018"), ("character_spacing", True),
])
def test_geometry_validation(name, value):
    with pytest.raises(ValueError, match=name):
        SevenSegmentGeometry(**{name: value})


def test_geometry_is_immutable():
    with pytest.raises(FrozenInstanceError):
        DEFAULT_SEVEN_SEGMENT_GEOMETRY.width_ratio = .6


@pytest.mark.parametrize("height,zoom", [(6, .25), (25, 1), (49, 2), (97, 3)])
@pytest.mark.parametrize("count", [1, 3, 4, 7])
def test_native_measurement(height, zoom, count):
    border = 1.5 * zoom
    h = (height - 2 * border) / 1.08
    w = h * .52
    pad = h * .04
    group = w * (count + .23 * (count - 1))
    expected = (border, h, w, pad, group)
    assert display_geometry(height, count, zoom) == expected
    assert display_geometry(height, "0" * count, zoom) == expected
    assert display_width(height, count, zoom) == 2 * (border + pad) + group
    for index, (slot, base_width) in enumerate(character_slots("0" * count, 1.25, 2.5, w, h)):
        left = 1.25 + index * w * 1.23
        assert slot == (left, 2.5, left + w, 2.5 + h)
        assert base_width == w


def polygon_area(points):
    return abs(sum(x * v - y * u for (x, y), (u, v) in zip(
        points, points[1:] + points[:1], strict=True,
    ))) / 2


def separated(first, second):
    # Separating-axis test for convex polygons, including slanted polygons.
    for points in (first, second):
        for (x, y), (u, v) in zip(points, points[1:] + points[:1], strict=True):
            dx, dy = v - y, x - u
            length = math.hypot(dx, dy)
            a = [(px * dx + py * dy) / length for px, py in first]
            b = [(px * dx + py * dy) / length for px, py in second]
            if max(a) <= min(b) or max(b) <= min(a):
                return True
    return False


GEOMETRIES = tuple(SevenSegmentGeometry(*values) for values in product(
    (.40, .70), (.16, .32), (.005, .025), (.10, .40), (-5., 15.),
)) + (DEFAULT_SEVEN_SEGMENT_GEOMETRY, SevenSegmentGeometry(.60, .23, .012, .30, 7.))


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("height,zoom", [(6, .25), (25, 1), (97, 3)])
def test_geometry_corners_and_measured_slots(geometry, height, zoom):
    text = "-08:11"
    border, h, w, padding, group = display_geometry(height, text, zoom, geometry=geometry)
    x = border + padding
    y = border + padding
    slots = list(character_slots(text, x, y, w, h, geometry))
    previous = x
    for character, (slot, base_width) in zip(text, slots, strict=True):
        left, top, right, bottom = slot
        assert left >= previous - 1e-9
        assert right > left and bottom > top
        assert (top, bottom) == pytest.approx((y, y + h))
        previous = right
        segments = character_segments(character, left, top, base_width, h, geometry)
        assert len(segments) == (2 if character == ":" else 7)
        for points in segments:
            assert polygon_area(points) > 0
            assert all(left - 1e-9 <= px <= right + 1e-9 and
                       top - 1e-9 <= py <= bottom + 1e-9 for px, py in points)
        assert all(separated(a, b) for a, b in combinations(segments, 2))
    assert slots[-1][0][2] == pytest.approx(x + group)
    assert slots[-1][0][2] + border + padding == pytest.approx(
        display_width(height, text, zoom, geometry=geometry),
    )
    assert slots[3][1] < slots[0][1]


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_segment_thickness_before_shear(geometry):
    from dataclasses import replace

    geometry = replace(geometry, slant_degrees=0.)
    h = 100.
    w = h * geometry.width_ratio
    segments = digit_segments(0., 0., w, h, geometry)
    for index, points in enumerate(segments):
        axis = 1 if index in (0, 3, 6) else 0
        coordinates = [point[axis] for point in points]
        assert max(coordinates) - min(coordinates) == pytest.approx(w * geometry.thickness_ratio)


@pytest.mark.parametrize("slots", [0, -1, True, "", "a", "1.2"])
def test_invalid_measurement_text_or_count(slots):
    with pytest.raises(ValueError):
        display_width(25, slots)


@pytest.mark.parametrize("height,zoom", [(0, 1), (3, 1), (25, 0), (float("nan"), 1)])
def test_invalid_measurement_dimensions(height, zoom):
    with pytest.raises(ValueError):
        display_width(height, "123", zoom)
