"""Cell recognition uses native image evidence and current accepted geometry."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from cell_recognition.checkpoints import LoadedModel, TORCH_EXTRACTOR
from cell_recognition.models import ModelSpec, create_model
from cell_recognition.models.architecture import (ADAPTIVE_SURFACE_FILM_ARCHITECTURE, ADAPTIVE_SURFACE_PROTO_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE,
                                                  INDEPENDENT_ARCHITECTURE)
from recognition_lab.recognition.pipeline import Pipeline, Settings
from recognition_lab.recognition.provenance import DetectionProvenance, GeometryProvenance
from recognition_lab.recognition.results import Crop, Detection, GeometryResult, RecognitionResult
from tests.support.cells import publish
from tests.support.models import lifecycle_for_test_window
from tests.support.recognition import recognition_controller, recognition_session


def fixture(accepted=True):
    image = np.array(Image.fromarray(np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3)))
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
    handle = pipeline.cell.model.encoder.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape))
    output = pipeline.recognize_cells(image, result, grid)
    size = 9 if architecture == ADAPTIVE_SURFACE_FILM_ARCHITECTURE else 32
    handle.remove()
    assert calls == [(6, 3, size, size)]
    assert output.incremental_session.loaded_model is pipeline.cell
    board = output.board
    spans = output.execution_trace.spans
    forward = [span for span in spans if span.passes == 1]
    assert len(forward) == 1 and forward[0].inputs == 6 and forward[0].device == 'cpu'
    assert {span.name for span in spans} >= {'Extraction', 'Input preparation', 'Forward (synchronized)',
                                             'Decoding', 'Output materialization'}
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
    def recognize(session, pixels, x, y, *, trace=None):
        observed.append((session.loaded_model, pixels, x, y))
        return board
    monkeypatch.setattr('cell_recognition.incremental.IncrementalBoardSession.recognize_full', recognize)
    output = pipeline.recognize_cells(image, result, grid)
    assert output.board is board and observed[0][0] is pipeline.cell
    assert observed[0][1] is image
    assert observed[0][2] is grid.candidate_edges[0] and observed[0][3] is grid.candidate_edges[1]


def test_protonet_full_board_and_targeted_guard():
    image, result, grid = fixture()
    pipeline = pipeline_for(ADAPTIVE_SURFACE_PROTO_ARCHITECTURE)
    output = pipeline.recognize_cells(image, result, grid)
    assert output.incremental_session is None
    assert output.source_image is image and output.source_result is result and output.grid is grid
    assert output.board.visible_predictions.shape == (2, 3)
    np.testing.assert_array_equal(output.board.x_edges, grid.candidate_edges[0])
    assert output.execution_trace.spans and output.duration_ms >= 0
    with pytest.raises(ValueError, match='Incremental recognition is unsupported'):
        pipeline.recognize_cells(image, result, grid, cells=[(0, 0)])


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


def test_selection_retains_each_grid_until_snapshot_change():
    image, result, grid = fixture()
    second = GeometryResult(1, grid.crop, SimpleNamespace(accepted=True, final_lattice=None,
                            candidate_geometry=grid.compact_result.candidate_geometry))
    result.detections.append(Detection('grid', .8, (1, 1, 5, 5)))
    result.grids.append(second)
    pipeline = pipeline_for(INDEPENDENT_ARCHITECTURE)
    session = recognition_session(image, result)
    recognition_controller(session, pipeline)
    selection = session.selection
    selection.select(selection.snapshot.roots[0].id)
    first = publish(selection, pipeline.recognize_cells(image, result, grid))
    selection.select(selection.snapshot.roots[0].children[0].id)
    assert selection.cell_result is first
    selection.select(selection.snapshot.roots[1].id)
    assert selection.cell_result is None and selection.grid() is second
    publish(selection, pipeline.recognize_cells(image, result, second))
    assert len(selection.cell_results()) == 2
    selection.select(selection.snapshot.roots[0].id)
    assert selection.cell_result is first
    selection.replace(result, geometry_update=True)
    assert not selection.cell_results() and result.grids[0] is grid
    publish(selection, pipeline.recognize_cells(image, result, grid))
    selection.replace(None)
    assert not selection.cell_results()


def test_stale_geometry_and_selection_prerequisites():
    image, result, grid = fixture()
    pipeline = pipeline_for(INDEPENDENT_ARCHITECTURE)
    session = recognition_session(image, result)
    selection = session.selection
    selection.select(selection.snapshot.roots[0].id)
    controller = recognition_controller(session, pipeline)
    assert not controller.cell_prerequisites()
    pipeline.phase_id += 1
    assert 'current detection and geometry models' in controller.cell_prerequisites()
    with pytest.raises(ValueError, match='model has changed'):
        pipeline.recognize_cells(image, result, grid)
    pipeline.phase_id -= 1
    grid.compact_result.accepted = False
    assert 'accepted grid geometry' in controller.cell_prerequisites()
    selection.select(None)
    assert 'a selected grid with geometry' in controller.cell_prerequisites()


def test_async_result_retained_after_deselection_and_failure_clears_target():
    image, result, grid = fixture()
    pipeline = pipeline_for(INDEPENDENT_ARCHITECTURE)
    session = recognition_session(image, result)
    selection = session.selection
    selection.select(selection.snapshot.roots[0].id)
    pending = []
    warnings = []
    operations = SimpleNamespace(active=False, start_worker=lambda action, done, **kwargs: pending.append((action, done)))
    controller = recognition_controller(session, pipeline, operations, warn=lambda *args: warnings.append(args))
    publish(selection, pipeline.recognize_cells(image, result, grid))
    controller.run_cells()
    assert selection.cell_result is None and 'Recognizing' in selection.cell_status
    selection.select(None)
    completed = pending[0][0]()
    pending[0][1](completed)
    assert selection.selected is None and selection.cell_result is None
    selection.select(selection.snapshot.roots[0].id)
    assert selection.cell_result is completed
    controller.run_cells()
    from recognition_lab.app.operations import Operation
    operation = Operation(1, 'cell recognition', True, pending[-1][1])
    assert controller.handle_failure(operation, 'failure', 'details')
    assert selection.cell_result is None and 'failed' in selection.cell_status and warnings


def test_success_status_retains_board_and_upstream_results():
    image, result, grid = fixture()
    pipeline = pipeline_for(DUAL_HEAD_ARCHITECTURE)
    session = recognition_session(image, result)
    selection = session.selection
    selection.select(selection.snapshot.roots[0].id)
    redraws = []
    operations = SimpleNamespace(active=False, start_worker=lambda action, done, **kwargs: done(action()))
    controller = recognition_controller(session, pipeline, operations,
                                        derived_changed=lambda: redraws.append(selection.cell_result))
    controller.run_cells()
    assert selection.cell_result.board.rows == 2 and selection.cell_result.board.columns == 3
    assert '4 valid, 2 invalid' in selection.cell_status and 'ms' in selection.cell_status
    assert redraws == [None, selection.cell_result]
    assert selection.snapshot.result is result and result.grids[0] is grid


def test_model_load_failure_preserves_cells_success_and_unload_clear_them():
    image, result, grid = fixture()
    pipeline = pipeline_for(INDEPENDENT_ARCHITECTURE)
    session = recognition_session(image, result)
    selection = session.selection
    selection.select(selection.snapshot.roots[0].id)
    paths = SimpleNamespace(text=lambda: 'model.pt')
    def start(action, done, **kwargs):
        action(lambda *args: None)
        done(None)
    window = SimpleNamespace(pipeline=pipeline, session=session,
                             model_controls=SimpleNamespace(checkpoint_field=lambda key: paths,
                                                            device=SimpleNamespace(currentText=lambda: 'cpu')),
                             operations=SimpleNamespace(active=False, current_job=1, start_with_progress=start),
                             update_loaded=lambda: None, log_event=lambda *args: None)
    window.recognition_controller = recognition_controller(session, pipeline, window.operations)
    previous = publish(selection, pipeline.recognize_cells(image, result, grid))
    previous_model = pipeline.cell
    def fail(path, device):
        raise ValueError('bad checkpoint')
    pipeline.load_cell = fail
    with pytest.raises(ValueError, match='bad checkpoint'):
        lifecycle_for_test_window(window).model_action( 'cell', True)
    assert selection.cell_result is previous and pipeline.cell is previous_model
    def replace_model(path, device):
        pipeline.cell = object()
        pipeline.cell_identity = SimpleNamespace(sha256='digest', fingerprint_status='available')
        pipeline.cell_id += 1
    pipeline.load_cell = replace_model
    lifecycle_for_test_window(window).model_action( 'cell', True)
    assert selection.cell_result is None and pipeline.cell is not previous_model
    publish(selection, replace(previous, model_id=pipeline.cell_id))
    lifecycle_for_test_window(window).model_action( 'cell', False)
    assert selection.cell_result is None and pipeline.cell is None
    assert selection.snapshot.result is result and result.grids[0] is grid


def test_run_all_initializes_session_with_one_encoder_call(monkeypatch):
    image, result, grid = fixture()
    pipeline = pipeline_for(ADAPTIVE_SURFACE_FILM_ARCHITECTURE)
    monkeypatch.setattr(pipeline, 'detect', lambda *args: result)
    monkeypatch.setattr(pipeline, 'geometry', lambda *args: result)
    calls = []
    handle = pipeline.cell.model.encoder.register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
    full = pipeline.run_all(image, Settings(device='cpu'), pipeline.model_ids())
    assert full.cell_status == 'completed'
    session = full.cell.incremental_session
    updated = pipeline.recognize_cells(image, full.result, grid, session=session, cells=[(0, 2)])
    assert updated.board.incremental_workload.reused_cpu_predictions
    assert calls == [6]
    handle.remove()


@pytest.mark.parametrize('mode', ['RGB', 'RGBA', 'L', 'P'])
def test_native_rgb_conversion_matches_pillow(mode):
    from recognition_lab.recognition.pipeline import _native_rgb_array, _rgb_image
    image = Image.new(mode, (11, 7))
    if mode == 'P':
        image.putpalette([i for i in range(256) for _ in range(3)])
    expected = np.asarray(image.convert('RGB'))
    np.testing.assert_array_equal(_native_rgb_array(image), expected)
    assert (_rgb_image(image) is image) == (mode == 'RGB')


def test_empty_targeted_request_never_converts_image(monkeypatch):
    image, result, grid = fixture()
    pipeline = pipeline_for(INDEPENDENT_ARCHITECTURE)
    first = pipeline.recognize_cells(image, result, grid)
    monkeypatch.setattr('recognition_lab.recognition.pipeline._native_rgb_array',
                        lambda image: pytest.fail('empty request converted screenshot'))
    with pytest.raises(ValueError, match='at least one cell'):
        pipeline.recognize_cells(image, result, grid, session=first.incremental_session, cells=[])


@pytest.mark.parametrize('mode', ['RGB', 'RGBA', 'L', 'P'])
def test_cell_recognition_matches_previous_rgb_conversion(monkeypatch, mode):
    from recognition_lab.recognition import pipeline as pipeline_module
    image, result, grid = fixture()
    image = Image.fromarray(image).convert(mode)
    pipeline = pipeline_for(ADAPTIVE_SURFACE_FILM_ARCHITECTURE)
    optimized = pipeline_module._native_rgb_array
    monkeypatch.setattr(pipeline_module, '_native_rgb_array', lambda image: np.asarray(image.convert('RGB')))
    old = pipeline.recognize_cells(image, result, grid)
    monkeypatch.setattr(pipeline_module, '_native_rgb_array', optimized)
    new = pipeline.recognize_cells(image, result, grid)
    for name in ('extraction_valid', 'source_rectangles', 'cell_images', 'visible_predictions',
                 'visible_probabilities', 'confidence', 'surface_probabilities', 'content_probabilities', 'invalid_mass'):
        np.testing.assert_array_equal(getattr(old.board, name), getattr(new.board, name))
