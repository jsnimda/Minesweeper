from dataclasses import replace

import numpy as np
import pytest

from recognition_lab.capture.frame import CaptureProvenance, Frame
from recognition_lab.recognition.results import DesktopMapping
from tests.integration.test_capture_continuation import initialized, window
from tests.support.cells import board, grids_result, publish, recognition


MAPPING = DesktopMapping(2, 3, 16, 10, 32, 20)
CAPTURE = CaptureProvenance('Qt', None, (2, 3, 16, 10), True)


def frame(mapping=MAPPING, size=(32, 20)):
    return Frame(np.zeros((size[1], size[0], 3), dtype=np.uint8), mapping, 'mock', CAPTURE)


def test_geometry_refresh_invalidates_old_cell_result_and_restores_inspected_cell(window):
    window.set_frame(frame())
    original = initialized(window)
    selection = window.session.selection
    old_result = selection.snapshot.result
    generation = window.session.generation
    window.session.refresh_frame(frame())
    assert window.session.generation == generation + 1
    assert window.session.result.carried_geometry
    assert len(window.session.result.grids) == len(window.session.result.detections) == 1
    assert window.session.result.grids[0].accepted_geometry is not None
    assert selection.cell_result is None and not selection.refresh_cells
    assert not selection.publish_cell_result(selection.geometry_id(), original)
    fresh = recognition(window.session.frame.image, window.session.result,
                        window.session.result.grids[0], board())
    publish(selection, fresh)
    assert selection.selected_cell == (1, 2)
    assert old_result is not window.session.result


def test_refresh_needs_no_cell_recognition_and_keeps_only_selected_grid(window):
    window.set_frame(frame())
    result = grids_result(board(), board(offset=12))
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    state.select(state.snapshot.geometry_id(1))
    window.session.refresh_frame(frame())
    assert window.session.result.carried_geometry
    assert len(window.session.result.grids) == len(window.session.result.detections) == 1
    assert window.session.result.grids[0].detection_index == 0
    assert window.session.result.detections[0] is result.detections[1]
    assert state.cell_result is None


@pytest.mark.parametrize(('problem', 'message'), [
    ('dimensions', 'dimensions'),
    ('mapping', 'desktop mapping'),
    ('missing', 'provenance'),
    ('geometry', 'incompatible'),
])
def test_incompatible_refresh_leaves_state_unchanged(window, problem, message):
    window.set_frame(frame())
    if problem == 'geometry':
        invalid = grids_result(board())
        invalid.grids[0].compact_result.candidate_geometry.x_edges[-1] = 100
        window.recognition_controller.accept_result(invalid)
    else:
        initialized(window)
    session = window.session
    old = (session.frame, session.generation, session.selection.snapshot)
    new = frame()
    if problem == 'missing':
        new = replace(new, capture=None)
    elif problem == 'dimensions':
        new = frame(size=(33, 20))
    elif problem == 'mapping':
        new = replace(new, mapping=replace(MAPPING, origin_x=4))
    with pytest.raises(ValueError, match=message):
        session.refresh_frame(new)
    assert (session.frame, session.generation, session.selection.snapshot) == old
