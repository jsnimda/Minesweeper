from itertools import combinations

from recognition_lab.viewer.annotation_placement import Annotation, overlapping_annotations, place_annotations


def annotation(name, origin, bounds=(0, 0, 8, 4), *, anchor_y=None, reference_span=None):
    if reference_span is None:
        reference_span = (origin[0] + bounds[0], origin[0] + bounds[2])
    return Annotation(name, 0, 0, bounds, (8, 4), origin,
                      origin[1] if anchor_y is None else anchor_y, reference_span)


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


def test_source_anchor_priority_preserves_separated_preferred_origins():
    for preferred, expected in [(2, 2), (8, 10), (16, 16)]:
        annotations = [
            annotation('later', (0, preferred), anchor_y=20),
            annotation('earlier', (0, 6), anchor_y=10),
        ]
        assert_placements(annotations, {'earlier': (0, 6), 'later': (0, expected)})
        assert_placements(annotations[:1], {'later': (0, preferred)})


def test_chained_collision_rechecks_earlier_labels_and_stops_at_first_gap():
    annotations = [
        annotation('target', (0, 2), anchor_y=4),
        annotation('second blocker', (0, 5), anchor_y=1),
        annotation('first blocker', (0, 0), anchor_y=2),
        annotation('beyond gap', (0, 14), anchor_y=3),
    ]
    assert_placements(annotations, {'target': (0, 9), 'second blocker': (0, 5),
                                    'first blocker': (0, 0), 'beyond gap': (0, 14)})
    assert_placements(annotations[:2], {'target': (0, 9), 'second blocker': (0, 5)})
    assert_placements(annotations[:1], {'target': (0, 2)})


def test_overlap_marks_both_participants_and_excludes_edges_and_empty_bounds():
    bounds = [(0, 0, 4, 4), (3, 3, 6, 6), (5, 5, 8, 8),
              (4, 0, 6, 3), (0, 4, 3, 6), (2, 1, 2, 3), (10, 10, 11, 11)]
    assert overlapping_annotations(bounds) == {0, 1, 2}
    assert overlapping_annotations(bounds[::-1]) == {4, 5, 6}



def test_current_intersection_with_disjoint_reference_spans_stays_at_preferred_position():
    first = annotation('first', (0, 0), reference_span=(0, 4))
    distant = annotation('distant', (5, 0), reference_span=(5, 9))
    local = annotation('local', (1, 0), reference_span=(1, 4))

    assert place_annotations([first, distant, local]) == [(0, 0), (5, 0), (1, 4)]
