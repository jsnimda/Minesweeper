from itertools import combinations

import pytest

from recognition_lab.viewer.annotation_placement import Annotation, place_annotations


def annotation(name, *positions, bounds=(0, 0, 8, 4), priority=2):
    return Annotation(name, 0, 0, priority, bounds, (8, 4), positions)


def assert_placements(annotations, viewport, expected, *, source_per_logical_pixel=1):
    origins = place_annotations(annotations, viewport, source_per_logical_pixel)

    assert len(origins) == len(annotations)
    assert {item.text: origin for item, origin in zip(annotations, origins)} == expected
    rectangles = []
    for item, origin in zip(annotations, origins):
        if origin is None:
            continue
        x, y = origin
        l, t, r, b = item.bounds
        left, top, right, bottom = x + l, y + t, x + r, y + b
        vx, vy, vr, vb = viewport
        assert vx <= left < right <= vr
        assert vy <= top < bottom <= vb
        rectangles.append((left, top, right, bottom))

    for (l, t, r, b), (other_l, other_t, other_r, other_b) in combinations(rectangles, 2):
        assert r <= other_l or other_r <= l or b <= other_t or other_b <= t


def test_fractional_bounds_and_negative_origins_preserve_touching_positions():
    annotations = [
        annotation('left', (-8.75, -5.125), bounds=(0, 0, 8.25, 4.5)),
        annotation('right', (-0.5, -5.125), bounds=(0, 0, 8.25, 4.5)),
    ]

    assert_placements(annotations, (-8.75, -5.125, 7.75, -0.625),
                      {'left': (-8.75, -5.125), 'right': (-0.5, -5.125)})


@pytest.mark.parametrize(('before_boundary', 'after_boundary', 'alternative'), [
    ((30, 5), (32.25, 5), (38, 5)),
    ((5, 30), (5, 32.25), (5, 34)),
])
def test_collision_with_rectangle_spanning_spatial_bucket_boundary(
        before_boundary, after_boundary, alternative):
    # At this scale the bucket boundary is at source coordinate 32.
    annotations = [
        annotation('spanning', before_boundary),
        annotation('neighbor', after_boundary, alternative),
    ]

    assert_placements(annotations, (0, 0, 64, 64),
                      {'spanning': before_boundary, 'neighbor': alternative},
                      source_per_logical_pixel=0.5)


def test_ink_overhang_reserves_space_beyond_background():
    annotations = [
        annotation('overhang', (8, 4), (8.5, 4), bounds=(-0.5, 0, 8, 4)),
        annotation('higher priority', (0, 4), priority=1),
    ]

    assert_placements(annotations, (0, 0, 20, 12),
                      {'overhang': (8.5, 4), 'higher priority': (0, 4)})


def test_equal_priority_reserves_in_submission_order():
    first = annotation('first', (0, 0), (10, 0))
    second = annotation('second', (0, 0), (10, 0))
    viewport = (0, 0, 20, 8)

    assert_placements([first, second], viewport, {'first': (0, 0), 'second': (10, 0)})
    assert_placements([second, first], viewport, {'second': (0, 0), 'first': (10, 0)})


@pytest.mark.parametrize('oversized_bounds', [(0, 0, 8.25, 4), (0, 0, 8, 4.25)])
def test_annotation_larger_than_viewport_is_suppressed(oversized_bounds):
    annotations = [
        annotation('oversized', (0, 0), (-0.25, -0.25), bounds=oversized_bounds, priority=0),
        annotation('exact fit', (0, 0)),
    ]

    assert_placements(annotations, (0, 0, 8, 4), {'oversized': None, 'exact fit': (0, 0)})
