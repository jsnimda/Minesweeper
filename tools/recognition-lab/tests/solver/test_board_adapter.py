from dataclasses import replace

import numpy as np
import pytest

from cell_recognition.inference import BoardRecognitionResult, InferenceTiming
from cell_recognition.labels import VISIBLE_CLASSES
from minesweeper.solver.analysis import AnalysisStatus, analyze_board
from recognition_lab.solver_adapter import board_from_recognition


def prediction(names):
    ids = np.array([[VISIBLE_CLASSES.index(name) for name in row] for row in names], dtype=np.int64)
    rows, cols = ids.shape
    return BoardRecognitionResult(
        x_edges=np.arange(cols + 1, dtype=float), y_edges=np.arange(rows + 1, dtype=float),
        source_rectangles=np.zeros((rows, cols, 4)), cell_images=np.zeros((rows, cols, 1, 1, 3)),
        extraction_valid=np.ones((rows, cols), dtype=bool), visible_predictions=ids,
        visible_probabilities=np.zeros((rows, cols, len(VISIBLE_CLASSES))),
        surface_probabilities=None, content_probabilities=None, invalid_mass=None,
        timing=InferenceTiming(0, 0, 0, 0, 0),
    )


def test_class_mapping_coordinates_and_immutability():
    result = prediction([['revealed_empty', 'one', 'two', 'three', 'four', 'five'],
                         ['six', 'seven', 'eight', 'hidden', 'flag', 'question_mark']])
    before = result.visible_predictions.copy()
    board = board_from_recognition(result, total_mines=4)
    assert board.cells == ((0, 1, 2, 3, 4, 5), (6, 7, 8, -1, -1, -1))
    assert (board.rows, board.columns, board.total_mines) == (2, 6, 4)
    assert np.array_equal(result.visible_predictions, before)
    assert result.extraction_valid.all()
    assert board_from_recognition(result).total_mines is None


@pytest.mark.parametrize('name', ['mine', 'exploded_mine', 'wrong_flag', 'flag_on_mine'])
def test_terminal_classes_are_rejected(name):
    with pytest.raises(ValueError, match=rf'unsupported terminal-game class .*{name}.*\(0, 1\)'):
        board_from_recognition(prediction([['hidden', name]]))


def test_invalid_extraction_slot_is_rejected():
    result = prediction([['hidden', 'hidden'], ['hidden', 'one']])
    result.extraction_valid[1, 0] = False
    with pytest.raises(ValueError, match=r'invalid extraction slot at \(1, 0\)'):
        board_from_recognition(result)


@pytest.mark.parametrize('bad', [-1, 16, 1.5, True])
def test_invalid_class_ids(bad):
    result = prediction([['hidden']])
    result = replace(result, visible_predictions=np.array([[bad]]))
    with pytest.raises(ValueError, match=r'invalid class ID at \(0, 0\)'):
        board_from_recognition(result)


def test_invalid_shapes_and_mine_count():
    result = prediction([['one', 'hidden']])
    with pytest.raises(ValueError, match='matching nonempty 2D shapes'):
        board_from_recognition(replace(result, visible_predictions=np.array([[1]])))
    with pytest.raises(ValueError, match='matching nonempty 2D shapes'):
        board_from_recognition(replace(result, extraction_valid=np.ones((0, 2), dtype=bool),
                                       visible_predictions=np.empty((0, 2), dtype=int)))
    with pytest.raises(ValueError, match='boolean array'):
        board_from_recognition(replace(result, extraction_valid=np.ones((1, 2), dtype=int)))
    with pytest.raises(ValueError, match='total_mines'):
        board_from_recognition(result, total_mines=3)


def test_end_to_end_synthetic_recognition():
    result = prediction([['one', 'hidden', 'hidden']])
    analysis = analyze_board(board_from_recognition(result, total_mines=1))
    assert analysis.status == AnalysisStatus.COMPLETE
    assert analysis.mines == ((0, 1),)
    assert analysis.safe == ((0, 2),)
    assert analysis.unresolved == ()


def test_boolean_object_prediction_is_not_an_integer_class():
    result = replace(prediction([['hidden']]), visible_predictions=np.array([[True]], dtype=object))
    with pytest.raises(ValueError, match='invalid class ID'):
        board_from_recognition(result)
