"""Exact integer coordinate sampling for non-overlapping desktop windows."""
import random

import pytest

from synthetic_scenes.render import _feasible_window_positions, _sample_window_position


def coordinates(regions):
    return [(x, y) for x1, y1, x2, y2 in regions
            for y in range(y1, y2 + 1) for x in range(x1, x2 + 1)]


def exhaustive(work, width, height, boxes):
    left, top, right, bottom = work
    return {(x, y) for x in range(left, right - width + 1)
            for y in range(top, bottom - height + 1)
            if all(x + width <= x1 or x >= x2 or y + height <= y1 or y >= y2
                   for x1, y1, x2, y2 in boxes)}


@pytest.mark.parametrize('work,width,height,boxes', [
    ((0, 0, 5, 4), 2, 2, []),  # Empty desktop.
    ((0, 0, 5, 4), 2, 2, [(0, 0, 5, 4)]),  # Fully blocked.
    ((0, 0, 4, 4), 2, 2, [(0, 0, 2, 4), (2, 0, 4, 2)]),  # One position.
    ((0, 0, 5, 4), 2, 2, [(0, 0, 2, 4), (4, 0, 5, 4)]),  # One column.
    ((2, 3, 8, 9), 2, 2, [(3, 4, 6, 6), (4, 5, 7, 8)]),  # Overlapping exclusions.
    ((7, 11, 12, 16), 2, 2, [(7, 11, 9, 13)]),  # Offset origin and touching.
])
def test_regions_match_exhaustive_positions(work, width, height, boxes):
    regions = _feasible_window_positions(work, width, height, boxes)
    actual = coordinates(regions)
    assert len(actual) == len(set(actual))
    assert set(actual) == exhaustive(work, width, height, boxes)


def test_single_position_and_touching():
    work, boxes = (0, 0, 4, 4), [(0, 0, 2, 4), (2, 0, 4, 2)]
    assert _sample_window_position(work, 2, 2, boxes, random.Random(4)) == (2, 2)
    assert _sample_window_position(work, 2, 2, [(0, 0, 4, 4)], random.Random(4)) is None


def test_uniform_mapping_of_all_offsets_across_unequal_regions():
    work, boxes = (0, 0, 6, 4), [(2, 1, 3, 3)]
    regions = _feasible_window_positions(work, 1, 1, boxes)
    sizes = [(x2 - x1 + 1) * (y2 - y1 + 1) for x1, y1, x2, y2 in regions]
    assert len(set(sizes)) > 1
    class OffsetRng:
        def __init__(self, offset): self.offset = offset
        def randrange(self, total):
            assert total == sum(sizes)
            return self.offset
    samples = [_sample_window_position(work, 1, 1, boxes, OffsetRng(i)) for i in range(sum(sizes))]
    assert len(samples) == len(set(samples))
    assert set(samples) == exhaustive(work, 1, 1, boxes)


def test_seeded_sampling_is_deterministic():
    args = ((3, 4, 12, 13), 2, 3, [(5, 6, 8, 9)])
    first, second = random.Random(17), random.Random(17)
    assert [_sample_window_position(*args, first) for _ in range(20)] == [
        _sample_window_position(*args, second) for _ in range(20)]


def test_small_rectangles_against_exhaustive_oracle():
    work = (1, 2, 5, 6)
    boxes = [(1, 2, 3, 4), (2, 3, 5, 5), (4, 2, 5, 6)]
    for width in range(1, 5):
        for height in range(1, 5):
            for mask in range(1 << len(boxes)):
                placed = [box for i, box in enumerate(boxes) if mask & (1 << i)]
                actual = coordinates(_feasible_window_positions(work, width, height, placed))
                assert len(actual) == len(set(actual))
                assert set(actual) == exhaustive(work, width, height, placed)
