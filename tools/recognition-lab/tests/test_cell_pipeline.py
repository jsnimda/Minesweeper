from conftest import lifecycle_for_test_window
"""Cell recognition uses native image evidence and current accepted geometry."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from cell_recognition.checkpoints import LoadedModel, TORCH_EXTRACTOR
from cell_recognition.models import ModelSpec, create_model
from cell_recognition.models.architecture import (ADAPTIVE_SURFACE_FILM_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE,
                                                  INDEPENDENT_ARCHITECTURE)
from recognition_lab.recognition.pipeline import Pipeline
from recognition_lab.recognition.provenance import DetectionProvenance, GeometryProvenance
from recognition_lab.recognition.state import RecognitionSelection
from recognition_lab.recognition.results import Crop, Detection, GeometryResult, RecognitionResult
from recognition_lab.app.main_window import MainWindow


def fixture(accepted=True):
    image = Image.fromarray(np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3))
    detection = Detection('grid', .9, (4, 2, 29, 19))
    x, y = np.array([-1., 5.5, 18.25, 29.]), np.array([2.25, 9.5, 19.])
    grid = GeometryResult(0, Crop((4, 2, 29, 19), False),
                          SimpleNamespace(accepted=accepted, final_lattice=None,
                                          candidate_geometry=SimpleNamespace(x_edges=x, y_edges=y)))
    result = RecognitionResult([detection], [grid], detection_provenance=DetectionProvenance('cpu', 'cpu', '/d', 1, 1280, .25),
                               geometry_provenance=GeometryProvenance('cpu', 'cpu', '/g', 2, 0, 8))
    return image, result, grid


def pipeline_for(architecture):
    spec = ModelSpec(architecture=architecture)
    pipeline = Pipeline()
    pipeline.cell = LoadedModel(create_model(spec).eval(), spec, {'extraction_implementation': TORCH_EXTRACTOR,
                                                                 'preprocessing': {'extraction_method': 'hybrid'}})
    pipeline.cell_id = 3
    pipeline.yolo, pipeline.phase = object(), object()
    pipeline.yolo_id, pipeline.phase_id = 1, 2
    return pipeline


@pytest.mark.parametrize('architecture', [INDEPENDENT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE,
                                          ADAPTIVE_SURFACE_FILM_ARCHITECTURE])
def test_native_frame_accepted_geometry_and_row_major_cells(architecture):
    image, result, grid = fixture()
    pipeline = pipeline_for(architecture)
    calls = []
    if architecture in (BOARD_CONTEXT_ARCHITECTURE, ADAPTIVE_SURFACE_FILM_ARCHITECTURE):
        def inspect(module, args):
            calls.append((args[0].shape, args[1].tolist(), args[2].tolist()))
        handle = pipeline.cell.model.register_forward_pre_hook(inspect)
    output = pipeline.recognize_cells(image, result, grid)
    size = 9 if architecture == ADAPTIVE_SURFACE_FILM_ARCHITECTURE else 32
    if architecture in (BOARD_CONTEXT_ARCHITECTURE, ADAPTIVE_SURFACE_FILM_ARCHITECTURE):
        handle.remove()
        assert calls == [((6, 3, size, size), [0, 6], [False, True, True, False, True, True])]
    board = output.board
    assert output.source_image is image and output.source_result is result and output.grid is grid
    assert output.model_id == 3 and output.duration_ms >= 0 and output.execution_device == 'cpu'
    np.testing.assert_array_equal(board.x_edges, grid.candidate_edges[0])
    np.testing.assert_array_equal(board.y_edges, grid.candidate_edges[1])
    np.testing.assert_array_equal(board.extraction_valid, [[False, True, True], [False, True, True]])
    np.testing.assert_array_equal(board.source_rectangles[1, 2], [18.25, 9.5, 29., 19.])
    assert board.visible_predictions.shape == (2, 3) and board.cell_images.shape == (2, 3, size, size, 3)
    assert np.all(board.cell_images[:, 0] == 0)


def test_pipeline_passes_full_rgb_image_and_global_edges(monkeypatch):
    image, result, grid = fixture()
    pipeline = pipeline_for(INDEPENDENT_ARCHITECTURE)
    observed = []
    board = object()
    def recognize(loaded, pixels, x, y):
        observed.append((loaded, pixels.copy(), x, y))
        return board
    monkeypatch.setattr('cell_recognition.inference.recognize_board', recognize)
    output = pipeline.recognize_cells(image, result, grid)
    assert output.board is board and observed[0][0] is pipeline.cell
    np.testing.assert_array_equal(observed[0][1], np.asarray(image))
    assert observed[0][2] is grid.candidate_edges[0] and observed[0][3] is grid.candidate_edges[1]


def test_prerequisites_and_rejected_or_foreign_geometry():
    image, result, grid = fixture()
    pipeline = pipeline_for(INDEPENDENT_ARCHITECTURE)
    with pytest.raises(ValueError, match='image'):
        pipeline.recognize_cells(None, result, grid)
    pipeline.cell = None
    with pytest.raises(RuntimeError, match='cell recognition model'):
        pipeline.recognize_cells(image, result, grid)
    pipeline = pipeline_for(INDEPENDENT_ARCHITECTURE)
    with pytest.raises(ValueError, match='current geometry'):
        pipeline.recognize_cells(image, result, None)
    with pytest.raises(ValueError, match='current geometry'):
        pipeline.recognize_cells(image, RecognitionResult(), grid)
    grid.compact_result.accepted = False
    with pytest.raises(ValueError, match='accepted geometry'):
        pipeline.recognize_cells(image, result, grid)


def test_selection_invalidates_only_on_grid_or_snapshot_change():
    _, result, grid = fixture()
    second = GeometryResult(1, grid.crop, SimpleNamespace(accepted=True, final_lattice=None,
                          candidate_geometry=grid.compact_result.candidate_geometry))
    result.detections.append(Detection('grid', .8, (1, 1, 5, 5)))
    result.grids.append(second)
    selection = RecognitionSelection()
    selection.replace(result)
    selection.select(selection.snapshot.roots[0].id)
    marker = object()
    selection.cell_result = marker
    selection.select(selection.snapshot.roots[0].children[0].id)
    assert selection.cell_result is marker
    selection.select(selection.snapshot.roots[1].id)
    assert selection.cell_result is None and selection.grid() is second
    selection.cell_result = marker
    selection.replace(result, geometry_update=True)
    assert selection.cell_result is None and result.grids[0] is grid
    selection.cell_result = marker
    selection.replace(None)
    assert selection.cell_result is None


def test_stale_geometry_and_selection_prerequisites():
    image, result, grid = fixture()
    pipeline = pipeline_for(INDEPENDENT_ARCHITECTURE)
    selection = RecognitionSelection(); selection.replace(result); selection.select(selection.snapshot.roots[0].id)
    window = SimpleNamespace(frame=SimpleNamespace(image=image), pipeline=pipeline, recognition=selection,
                             result=result, selected_grid=selection.grid)
    assert not MainWindow.cell_prerequisites(window)
    pipeline.phase_id += 1
    assert 'current detection and geometry models' in MainWindow.cell_prerequisites(window)
    with pytest.raises(ValueError, match='model has changed'):
        pipeline.recognize_cells(image, result, grid)
    pipeline.phase_id -= 1
    grid.compact_result.accepted = False
    assert 'accepted grid geometry' in MainWindow.cell_prerequisites(window)
    selection.select(None)
    assert 'a selected grid with geometry' in MainWindow.cell_prerequisites(window)


def test_async_result_ignored_if_grid_changes_and_failure_clears(monkeypatch):
    image, result, grid = fixture()
    pipeline = pipeline_for(INDEPENDENT_ARCHITECTURE)
    selection = RecognitionSelection(); selection.replace(result); selection.select(selection.snapshot.roots[0].id)
    selection.cell_result = object()
    pending = []
    window = SimpleNamespace(frame=SimpleNamespace(image=image), pipeline=pipeline,
                             recognition=selection, result=result, selected_grid=selection.grid,
                             show_diagnostics=lambda: None, redraw=lambda: None,
                             operations=SimpleNamespace(active=False, start_worker=lambda action, done, **kwargs: pending.append((action, done))),
                             cell_prerequisites=lambda: MainWindow.cell_prerequisites(window))
    MainWindow.run_cells(window)
    assert selection.cell_result is None and 'Recognizing' in selection.cell_status
    selection.select(None)
    pending[0][1](object())
    assert selection.cell_result is None
    selection.select(selection.snapshot.roots[0].id)
    MainWindow.run_cells(window)
    warnings = []
    monkeypatch.setattr('recognition_lab.app.main_window.QMessageBox', SimpleNamespace(warning=lambda *args: warnings.append(args)))
    from recognition_lab.app.operations import Operation
    operation = Operation(1, 'cell recognition', True, pending[-1][1])
    window.log_event = lambda *args: None
    MainWindow.operation_failed(window, operation, 'failure', 'details')
    assert selection.cell_result is None and 'failed' in selection.cell_status and warnings


def test_success_status_retains_board_and_upstream_results():
    image, result, grid = fixture()
    pipeline = pipeline_for(DUAL_HEAD_ARCHITECTURE)
    selection = RecognitionSelection(); selection.replace(result); selection.select(selection.snapshot.roots[0].id)
    redraws = []
    window = SimpleNamespace(frame=SimpleNamespace(image=image), pipeline=pipeline,
                             recognition=selection, result=result, selected_grid=selection.grid,
                             show_diagnostics=lambda: None, redraw=lambda: redraws.append(selection.cell_result),
                             operations=SimpleNamespace(active=False, start_worker=lambda action, done, **kwargs: done(action())),
                             cell_prerequisites=lambda: MainWindow.cell_prerequisites(window))
    MainWindow.run_cells(window)
    assert selection.cell_result.board.rows == 2 and selection.cell_result.board.columns == 3
    assert '4 valid, 2 invalid' in selection.cell_status and 'ms' in selection.cell_status
    assert redraws == [None, selection.cell_result]
    assert selection.snapshot.result is result and result.grids[0] is grid


def test_model_load_failure_preserves_cells_success_and_unload_clear_them():
    image, result, grid = fixture()
    pipeline = pipeline_for(INDEPENDENT_ARCHITECTURE)
    selection = RecognitionSelection(); selection.replace(result); selection.select(selection.snapshot.roots[0].id)
    marker = object(); selection.cell_result = marker
    paths = SimpleNamespace(text=lambda: 'model.pt')
    def start(action, done, **kwargs):
        action(lambda *args: None)
        done(None)
    window = SimpleNamespace(pipeline=pipeline, recognition=selection,
                             model_controls=SimpleNamespace(checkpoint_field=lambda key: paths,
                                                            device=SimpleNamespace(currentText=lambda: 'cpu')),
                             operations=SimpleNamespace(active=False, current_job=1, start_with_progress=start),
                             invalidate_cells=selection.clear_cells,
                             update_loaded=lambda: None, log_event=lambda *args: None)
    previous_model = pipeline.cell
    def fail(path, device):
        raise ValueError('bad checkpoint')
    pipeline.load_cell = fail
    with pytest.raises(ValueError, match='bad checkpoint'):
        lifecycle_for_test_window(window).model_action( 'cell', True)
    assert selection.cell_result is marker and pipeline.cell is previous_model
    def replace(path, device):
        pipeline.cell = object()
        pipeline.cell_identity = SimpleNamespace(sha256='digest', fingerprint_status='available')
        pipeline.cell_id += 1
    pipeline.load_cell = replace
    lifecycle_for_test_window(window).model_action( 'cell', True)
    assert selection.cell_result is None and pipeline.cell is not previous_model
    selection.cell_result = marker
    lifecycle_for_test_window(window).model_action( 'cell', False)
    assert selection.cell_result is None and pipeline.cell is None
    assert selection.snapshot.result is result and result.grids[0] is grid
