from itertools import combinations

from recognition_lab.viewer.annotation_placement import Annotation, place_annotations


def annotation(name, origin, bounds=(0, 0, 8, 4)):
    return Annotation(name, 0, 0, bounds, (8, 4), origin)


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


def test_stacks_by_preferred_y_and_moves_down_only_as_far_as_required():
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


def test_equal_preferred_y_uses_submission_order():
    first = annotation('first', (0, 0))
    second = annotation('second', (1, 0))

    assert_placements([first, second], {'first': (0, 0), 'second': (1, 4)})
    assert_placements([second, first], {'second': (1, 0), 'first': (0, 4)})
