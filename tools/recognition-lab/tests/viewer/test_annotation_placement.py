from itertools import combinations

from recognition_lab.viewer.annotation_placement import Annotation, overlapping_annotations, place_annotations


def annotation(name, origin, bounds=(0, 0, 8, 4), *, anchor_y=None, reference_span=None):
    x, y = origin
    if reference_span is None:
        reference_span = (x + bounds[0], x + bounds[2])
    return Annotation(name, 0, 0, bounds, (8, 4), origin,
                      y if anchor_y is None else anchor_y, reference_span)


def assert_placements(annotations, expected):
    origins = place_annotations(annotations)

    assert len(origins) == len(annotations)
    assert {item.text: origin for item, origin in zip(annotations, origins)} == expected
    rectangles = []
    for item, (x, y) in zip(annotations, origins):
        assert x == item.preferred_origin[0]
        left, top, right, bottom = item.bounds
        rectangles.append((x + left, y + top, x + right, y + bottom))

    for (l, t, r, b), (other_l, other_t, other_r, other_b) in combinations(rectangles, 2):
        assert r <= other_l or other_r <= l or b <= other_t or other_b <= t


def test_fractional_negative_origins_and_touching_edges_stay_at_preferred_positions():
    annotations = [
        annotation('left', (-8.75, -5.125), bounds=(0, 0, 8.25, 4.5)),
        annotation('right', (-0.5, -5.125)),
        annotation('below left', (-8.75, -0.625)),
    ]
    assert_placements(annotations, {item.text: item.preferred_origin for item in annotations})


def test_stacks_by_source_anchor_y_and_moves_down_only_as_far_as_required():
    annotations = [
        annotation('third', (6, 5)),
        annotation('first', (0, 1)),
        annotation('second', (1, 2)),
        annotation('separate span', (14, 2)),
        annotation('already clear', (1, 30)),
    ]
    assert_placements(annotations, {'first': (0, 1), 'second': (1, 5), 'third': (6, 9),
                                    'separate span': (14, 2), 'already clear': (1, 30)})


def test_overhang_affects_horizontal_overlap_and_vertical_clearance():
    annotations = [
        annotation('upper', (0, 2), bounds=(0, 0, 8, 4.5)),
        annotation('lower', (8, 5), bounds=(-0.5, -0.25, 8, 4)),
    ]
    assert_placements(annotations, {'upper': (0, 2), 'lower': (8, 6.75)})


def test_equal_source_y_uses_submission_order():
    first = annotation('first', (0, 0), anchor_y=2)
    second = annotation('second', (1, -1), anchor_y=2)

    assert_placements([first, second], {'first': (0, 0), 'second': (1, 4)})
    assert_placements([second, first], {'second': (1, -1), 'first': (0, 3)})


def test_crossing_preferred_origins_keep_source_order_and_restore_when_clear():
    for preferred, expected in [(2, 10), (8, 10), (16, 16)]:
        annotations = [
            annotation('lower', (0, preferred), anchor_y=20),
            annotation('upper', (0, 6), anchor_y=10),
        ]
        assert_placements(annotations, {'upper': (0, 6), 'lower': (0, expected)})


def test_collision_requires_overlap_in_both_spans():
    annotations = [
        annotation('upper', (0, 0), reference_span=(0, 6)),
        annotation('distant', (4, 0), reference_span=(6, 14)),
        annotation('nearby', (1, 0), reference_span=(1, 5)),
        annotation('currently clear', (12, 0), reference_span=(1, 5)),
    ]
    assert place_annotations(annotations) == [(0, 0), (4, 0), (1, 4), (12, 0)]


def test_overlap_marks_both_participants_and_excludes_edges_and_empty_bounds():
    bounds = [(0, 0, 4, 4), (3, 3, 6, 6), (5, 5, 8, 8),
              (4, 0, 6, 3), (0, 4, 3, 6), (2, 1, 2, 3), (10, 10, 11, 11)]
    assert overlapping_annotations(bounds) == {0, 1, 2}
    assert overlapping_annotations(bounds[::-1]) == {4, 5, 6}
