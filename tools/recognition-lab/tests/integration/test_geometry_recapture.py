from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtTest import QTest

from recognition_lab.app import main_window as ui
from recognition_lab.capture.frame import Frame
from recognition_lab.recognition.results import DesktopMapping
from recognition_lab.viewer.viewport import ViewportTransform
from tests.integration.test_capture_continuation import initialized, window, real_single_shot
from tests.support.cells import board, grids_result, publish, recognition


MAPPING = DesktopMapping(2, 3, 16, 10, 32, 20)


def frame(mapping=MAPPING, size=(32, 20)):
    return Frame(np.zeros((size[1], size[0], 3), dtype=np.uint8), mapping, 'mock')


def captured_region(window, monkeypatch):
    calls = []
    monkeypatch.setattr(ui, 'select_region', lambda *args: (2, 3, 16, 10))
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: (calls.append(args) or frame()))
    window.capture(True)
    return calls


def test_same_region_retains_only_selected_geometry_and_invalidates_state(window, monkeypatch):
    calls = captured_region(window, monkeypatch)
    original = initialized(window)
    selection = window.session.selection
    old_result = selection.snapshot.result
    generation = window.session.generation
    window.solver_controller._results[selection.geometry_id()] = SimpleNamespace(request=None)
    window.recapture_selected_geometry()
    assert calls[1] == calls[0]
    assert window.session.generation == generation + 1
    assert window.session.result.carried_geometry
    assert len(window.session.result.grids) == len(window.session.result.detections) == 1
    assert window.session.result.grids[0].accepted_geometry is not None
    assert selection.cell_result is None and not selection.refresh_cells
    assert not window.solver_controller._results
    assert not selection.publish_cell_result(selection.geometry_id(), original)
    fresh = recognition(window.session.frame.image, window.session.result,
                        window.session.result.grids[0], board())
    publish(selection, fresh)
    assert selection.selected_cell == (1, 2)
    assert old_result is not window.session.result


def test_refresh_needs_no_cell_recognition_and_keeps_only_selected_grid(window, monkeypatch):
    captured_region(window, monkeypatch)
    result = grids_result(board(), board(offset=12))
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    state.select(state.snapshot.geometry_id(1))
    window.recapture_selected_geometry()
    assert window.session.result.carried_geometry
    assert len(window.session.result.grids) == len(window.session.result.detections) == 1
    assert window.session.result.grids[0].detection_index == 0
    assert window.session.result.detections[0] is result.detections[1]
    assert state.cell_result is None


@pytest.mark.parametrize('mode', ['Source image', 'Recognized board'])
def test_refresh_preserves_navigation_and_mode(window, monkeypatch, mode):
    captured_region(window, monkeypatch)
    initialized(window)
    window.actions['geometry_viewer'].trigger()
    window.content_mode.setCurrentText(mode)
    transform = ViewportTransform(2.5, 17, -9)
    window.canvas.set_transform(transform)
    window.recapture_selected_geometry()
    assert window.content_mode.currentText() == mode
    if mode == 'Recognized board':
        assert window.canvas.image_size is None
        state = window.session.selection
        publish(state, recognition(window.session.frame.image, window.session.result,
                                   window.session.result.grids[0], board()))
        window.refresh_selection()
    assert window.canvas.mode == 'manual'
    assert window.canvas.transform == transform


@pytest.mark.parametrize('problem', ['dimensions', 'mapping', 'missing', 'geometry'])
def test_incompatible_refresh_leaves_state_unchanged(window, monkeypatch, problem):
    captured_region(window, monkeypatch)
    initialized(window)
    old = (window.session.frame, window.session.generation, window.session.selection.snapshot)
    warnings = []
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args))
    if problem == 'missing':
        window.session.frame.capture = None
        with pytest.raises(ValueError, match='provenance'):
            window.recapture_selected_geometry()
    else:
        if problem == 'geometry':
            window.session.selection.grid().compact_result.candidate_geometry.x_edges[-1] = 100
        new = frame(size=(33, 20)) if problem == 'dimensions' else frame(mapping=replace(MAPPING, origin_x=4))
        if problem == 'geometry':
            new = frame()
        monkeypatch.setattr(ui, 'capture_frame', lambda *args: new)
        window.recapture_selected_geometry()
        assert warnings
    assert (window.session.frame, window.session.generation, window.session.selection.snapshot) == old


def test_obsolete_refresh_does_not_capture(app, window, monkeypatch):
    captured_region(window, monkeypatch)
    initialized(window)
    warnings, captures = [], []
    monkeypatch.setattr(ui.QTimer, 'singleShot', real_single_shot)
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args))
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: captures.append(args))
    window.recapture_selected_geometry()
    window.set_frame(frame())
    QTest.qWait(400)
    assert not captures and warnings and 'obsolete' in warnings[0][2]
