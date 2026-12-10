import numpy as np
import pytest

from cell_recognition import (
    CONTENT_CLASSES,
    SURFACE_CLASSES,
    SURFACE_IGNORE_INDEX,
    VISIBLE_CLASSES,
    encode_cell_targets,
)


def test_class_names_and_indices_are_stable():
    assert VISIBLE_CLASSES == (
        "revealed_empty", "one", "two", "three", "four", "five", "six", "seven", "eight",
        "hidden", "flag", "mine", "exploded_mine", "wrong_flag", "question_mark", "flag_on_mine",
    )
    assert SURFACE_CLASSES == ("unrevealed", "revealed")
    assert CONTENT_CLASSES == (
        "none", "one", "two", "three", "four", "five", "six", "seven", "eight",
        "flag", "question_mark", "mine", "exploded_mine", "wrong_flag", "flag_on_mine",
    )
    assert SURFACE_IGNORE_INDEX == -1


def test_all_canonical_ids_map_to_row_major_targets_deterministically():
    states = np.arange(16).reshape(4, 4)
    first = encode_cell_targets(states)
    second = encode_cell_targets(states.tolist())
    np.testing.assert_array_equal(first.visible, states)
    np.testing.assert_array_equal(first.content, [
        [0, 1, 2, 3], [4, 5, 6, 7], [8, 0, 9, 11], [12, 13, 10, 14],
    ])
    np.testing.assert_array_equal(first.surface, [
        [1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 1], [1, 1, 0, 1],
    ])
    assert first.surface_valid.all()
    for name in ("visible", "content", "surface", "surface_valid"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))


def test_covered_and_opened_flags_have_distinct_content_classes():
    targets = encode_cell_targets(
        [[10, 15, 11, 12, 13, 14]],
        opened_surfaces=[[False, True, True, True, True, False]],
    )
    np.testing.assert_array_equal(targets.surface, [[0, 1, 1, 1, 1, 0]])
    np.testing.assert_array_equal(targets.content, [[9, 14, 11, 12, 13, 10]])
    assert targets.surface_valid.all()


@pytest.mark.parametrize("states", [
    [], [0, 1], [[]], [[-1]], [[16]], [[256]], [[False]], [[0.0]],
    [[np.nan]], [["1"]], [[0], [1, 2]],
])
def test_invalid_visible_annotations_are_rejected(states):
    with pytest.raises(ValueError):
        encode_cell_targets(states)


@pytest.mark.parametrize("opened", [[True], [[True, False]], [[1]], [["false"]]])
def test_invalid_surface_annotations_are_rejected(opened):
    with pytest.raises(ValueError, match="opened_surfaces"):
        encode_cell_targets([[0]], opened_surfaces=opened)


@pytest.mark.parametrize("state, opened", [(10, True), (15, False), (2, False)])
def test_inconsistent_surface_annotations_rejected(state, opened):
    with pytest.raises(ValueError, match="opened_surfaces"):
        encode_cell_targets([[state]], opened_surfaces=[[opened]])
