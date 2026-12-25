"""Exercise the accepted Run All archive and startup with offscreen Live inspection."""
from dataclasses import fields, replace
from io import BytesIO
import json
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
from PySide6.QtWidgets import QDialog
import torch

from cell_recognition.inference import BoardRecognitionResult, InferenceTiming
from grid_geometry.recognition.boundary_consensus import BoundaryConsensusResult, BoundaryVote, SideConsensus
from grid_geometry.recognition.boundary_evidence import BoundaryLatticeEvidence
from grid_geometry.recognition.boundary_search import BoundarySearchAttempt
from grid_geometry.recognition.boundary_snap import BoundaryPeak, SnappedBoundary
from grid_geometry.recognition.boundary_validation import BoundaryValidationResult
from grid_geometry.recognition.geometry_result import GlobalGeometry
from grid_geometry.recognition.lattice_consensus import LatticeConsensus
from grid_geometry.recognition.phase_evidence import CompactPrediction, PhaseProjection
from recognition_lab.app.main_window import MainWindow
from recognition_lab.inspection.inspector_controller import selected_numeric_result
from recognition_lab.capture.frame import Frame, FrameMetadata
from recognition_lab.recognition import persistence
from recognition_lab.recognition.pipeline import Pipeline
from recognition_lab.recognition.results import (
    CellModelSettings, CompleteRecognition, Crop, DesktopMapping, Detection, NumericRecognition,
)
from tests.support.cells import board, cell_pipeline, recognition
from tests.support.numeric import numeric_inference
from tests.support.observations import example, nodes
from tests.support.qt import wait_until


def make_outcome(marker=0):
    rgb = np.arange(200 * 200 * 3, dtype=np.uint32).astype(np.uint8).reshape(200, 200, 3).copy()
    rgb[0, 0] = marker
    frame = Frame(rgb, DesktopMapping(0, 0, 200, 200, 200, 200), 'fixture',
                  metadata=FrameMetadata('image file', file_path='/fixture.png'))
    result, trials, search = example(Image.fromarray(frame.image))
    sample = board()
    arrays = {field.name: getattr(sample, field.name) for field in fields(BoardRecognitionResult)
              if hasattr(sample, field.name)}
    arrays.update(extraction_valid=np.ones((2, 3), dtype=bool),
                  visible_logits=np.arange(96, dtype=np.float32).reshape(2, 3, 16),
                  surface_logits=np.ones((2, 3, 2), dtype=np.float16),
                  content_logits=np.ones((2, 3, 15), dtype=np.float32))
    predicted = BoardRecognitionResult(**arrays, timing=InferenceTiming(1, 2, 3, 4, 5))
    signal = np.arange(40, dtype=np.float32)
    phase = PhaseProjection(signal.astype(np.complex64), signal, signal.astype(np.complex64), signal)
    boundary = np.tile(np.array([[.5], [2.], [1.]], dtype=np.float32), (1, 40))
    compact = CompactPrediction(phase, (boundary,) * 4, np.linspace(0, 1, 5, dtype=np.float32))
    trials = tuple(replace(trial, observation=replace(trial.observation, compact_prediction=compact))
                   for trial in trials)
    search = replace(search, observations=tuple(replace(obs, compact_prediction=compact)
                   if obs.compact_prediction is not None else obs for obs in search.observations))
    peak = BoundaryPeak('left', 2.25, .75, 3, 2)
    recovered = replace(search.chains[0], attempts=(BoundarySearchAttempt(1, peak, None),),
                        status='resolved', source_position=2.25)
    search = replace(search, chains=(recovered, *search.chains[1:]))
    vote = BoundaryVote(1, SnappedBoundary(2.25, 0, 0., 0.))
    consensus = BoundaryConsensusResult(
        {'left': SideConsensus('left', (vote,), (0,), 2.25, 0., 0, 0, 0)}, None, ())
    grid = result.grids[0]
    grid.compact_result = replace(
        grid.compact_result, status='accepted',
        search=replace(grid.compact_result.search, trials=trials), boundary_search=search,
        validation=BoundaryValidationResult(consensus, True, ()),
        candidate_geometry=GlobalGeometry(predicted.x_edges, predicted.y_edges, (0, 3), (0, 2)),
        lattice_evidence=BoundaryLatticeEvidence((), LatticeConsensus(5., 6., 2., 3., (0,), (), False)),
    )
    grid.diagnostics = {'retained': ('accepted', np.float32(.125))}
    from recognition_lab.recognition.provenance import DetectionProvenance, GeometryProvenance
    result.detection_provenance = DetectionProvenance('cpu', 'cpu', '/detect', 1, 640, .25,
                                                      (640, 640), 'detector-hash')
    result.geometry_provenance = GeometryProvenance('cpu', 'cpu', '/geometry', 2, 8, 4, 'geometry-hash')
    result.detections.extend((Detection('timer', .875, (10, 0, 20, 10), 7),
                              Detection('grid', .7, grid.crop.box, 4)))
    second_grid = replace(grid, detection_index=2)
    result.grids.append(second_grid)
    result.job_scope, result.job_cell_status = 'all', 'completed'
    cell = replace(recognition(frame.image, result, grid, predicted),
                   model_settings=CellModelSettings('test architecture', 'test extractor', (('size', 32),), 10))
    crop = Image.fromarray(frame.image).crop((10, 0, 20, 10))
    prepared = crop.resize((20, 8))
    numeric = NumericRecognition(numeric_inference(crop, prepared, '011'), frame.image, result, 1,
                                 result.detections[1], Crop((10, 0, 20, 10), False), crop,
                                 4, '/numeric', 'numeric-hash', 'available', 'cpu', 10., 3)
    second_cell = replace(cell, grid=second_grid)
    return frame, CompleteRecognition(result, 'completed', cell_results={0: cell, 2: second_cell},
                                      numeric_results={1: numeric}, numeric_status='completed')


def publish(window, marker=0):
    frame, outcome = make_outcome(marker)
    window.set_frame(frame)
    window.recognition_controller.publish_complete(outcome, frame.image, (1, 2, 3), 4, frame=frame)
    assert window.session.result is outcome.result
    return frame, outcome


@pytest.fixture
def window(isolate_window_project_root):
    window = MainWindow()
    loaded = cell_pipeline()
    for stage in ('yolo', 'phase', 'cell'):
        setattr(window.pipeline, stage, getattr(loaded, stage))
        setattr(window.pipeline, stage + '_id', getattr(loaded, stage + '_id'))
    window.pipeline.numeric, window.pipeline.numeric_id = object(), 4
    return window


def test_round_trip_and_startup(window, monkeypatch):
    start = perf_counter()
    original, outcome = publish(window)
    saved_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    frame, result, cells, numbers, _ = persistence.load_run_all(window._saved_run_all)
    print(f'{window._saved_run_all.stat().st_size} bytes, publish/save {saved_ms:.1f} ms, '
          f'load {(perf_counter() - start) * 1000:.1f} ms')
    np.testing.assert_array_equal(frame.image, original.image)
    assert frame.metadata == original.metadata and frame.mapping == original.mapping
    assert not frame.image.flags.writeable
    assert result.detections == outcome.result.detections
    assert result.detection_result.source is frame
    assert result.geometry_evidence.detection is result.detection_result
    assert result.geometry_evidence.grids[0] is result.grids[0]
    assert result.detection_provenance == outcome.result.detection_provenance
    assert result.geometry_provenance == outcome.result.geometry_provenance
    actual = result.grids[0].compact_result
    expected = outcome.result.grids[0].compact_result
    assert actual.final_lattice == expected.final_lattice
    assert actual.boundary_search.chains[0].attempts == expected.boundary_search.chains[0].attempts
    assert actual.validation.consensus == expected.validation.consensus
    assert actual.search.trials[0].inference_ms == expected.search.trials[0].inference_ms
    tile = actual.search.trials[0].prepared
    assert tile is actual.plan.prepared.tiles[0] is actual.boundary_search.observations[0].prepared
    assert tile.image.tobytes() == expected.search.trials[0].prepared.image.tobytes()
    np.testing.assert_array_equal(tile.known_mask, expected.search.trials[0].prepared.known_mask)
    assert not tile.known_mask.flags.writeable
    phase = actual.search.trials[0].observation.compact_prediction
    assert phase is actual.boundary_search.observations[0].compact_prediction
    np.testing.assert_array_equal(phase.phase.x, expected.search.trials[0].observation.compact_prediction.phase.x)
    assert phase.phase.x.dtype == np.complex64 and not phase.phase.x.flags.writeable
    assert type(result.grids[0].diagnostics['retained'][1]) is np.float32
    assert set(cells) == {0, 2}
    assert cells[2].evidence.grid is result.grids[1]
    assert cells[2].evidence.original_detection_index == 2
    assert cells[2].board is cells[0].board
    cell = cells[0]
    assert cell.evidence.grid is result.grids[0] and cell.evidence.geometry is result.geometry_evidence
    assert cell.evidence.source is frame and cell.evidence.original_detection_index == 0
    assert cell.board.x_edges is actual.candidate_geometry.x_edges
    assert cell.model_settings == outcome.cell.model_settings
    assert cell.board.timing == outcome.cell.board.timing
    for field in fields(cell.board):
        array = getattr(cell.board, field.name)
        if isinstance(array, np.ndarray):
            before = getattr(outcome.cell.board, field.name)
            np.testing.assert_array_equal(array, before)
            assert array.dtype == before.dtype and not array.flags.writeable
    numeric = numbers[1]
    expected_numeric = outcome.numeric_results[1]
    assert numeric.evidence.source is frame and numeric.evidence.detection is result.detection_result
    assert numeric.evidence.display_detection is result.detections[1]
    assert numeric.evidence.original_detection_index == 1 and numeric.evidence.value == 11
    assert numeric.checkpoint_sha256 == expected_numeric.checkpoint_sha256
    assert numeric.inference.frame_path == expected_numeric.inference.frame_path
    assert torch.equal(numeric.inference.frame_logits, expected_numeric.inference.frame_logits)
    assert numeric.inference.frame_logits.dtype == expected_numeric.inference.frame_logits.dtype
    assert numeric.crop_image.tobytes() == expected_numeric.crop_image.tobytes()
    assert numeric.inference.input_image.tobytes() == expected_numeric.inference.input_image.tobytes()

    def forbidden(*args, **kwargs):
        pytest.fail('Startup ran recognition')

    for operation in ('detect', 'geometry', 'recognize_cells', 'recognize_numeric'):
        monkeypatch.setattr(Pipeline, operation, forbidden)
    restored = MainWindow()
    selection = restored.session.selection
    assert restored.pipeline.model_ids() == (None, None, None)
    np.testing.assert_array_equal(restored.session.frame.image, original.image)
    assert restored.workspace.currentWidget() is restored.viewer_container
    assert restored.history_recorder.current_context is None
    assert restored.history_timeline.scope is None
    assert restored.live_performance.view(restored.session.generation, selection, (), (), None, ()) == ((), ())
    selection.select(selection.snapshot.detection_id(1))
    restored.refresh_selection()
    assert selected_numeric_result(restored.session, restored.pipeline).inference.text == '011'
    assert restored.inspector_controller.inspect.topLevelItemCount() > 0
    assert restored.solver_controller.current_result is None
    observation = nodes(selection.snapshot)['observations'].children[0].id
    selection.select(observation)
    restored.refresh_selection()
    assert selection.snapshot.prepared(observation).image.tobytes() == tile.image.tobytes()
    selection.select(selection.snapshot.geometry_id(0))
    restored.refresh_selection()
    assert selection.cell_result is not None
    assert not restored.solver_controller.prerequisites()
    restored.solver_controller.run()
    wait_until(lambda: not restored.operations.active, "restored solver workflow")
    context = restored.history_recorder.current_context
    assert context is not None
    artifact = restored.recognition_history.cell_artifact(selection.cell_result, context.id)
    assert artifact is not None and artifact.producer_id is None
    restored.pipeline.yolo = restored.pipeline.phase = object()
    restored.pipeline.yolo_id, restored.pipeline.phase_id = 1, 2
    assert not restored.pipeline.geometry_is_current(restored.session.result)
    restored.pipeline.yolo_identity = SimpleNamespace(sha256='detector-hash')
    restored.pipeline.phase_identity = SimpleNamespace(sha256='geometry-hash')
    restored.pipeline.yolo_id, restored.pipeline.phase_id = 60, 61
    assert restored.pipeline.geometry_is_current(restored.session.result)


def test_safe_save_and_bad_startup(window, monkeypatch):
    path = window._saved_run_all
    assert persistence.load_run_all(path) is None
    publish(window, 1)
    old = path.read_bytes()
    with monkeypatch.context() as patch:
        def fail_replace(*args):
            raise OSError('replacement failed')
        patch.setattr(persistence.os, 'replace', fail_replace)
        frame, outcome = make_outcome(2)
        window.set_frame(frame)
        settled = []
        window.operations.finished.connect(lambda: settled.append(True))
        window.operations.start_worker(
            lambda: outcome, lambda value: window.recognition_controller.publish_complete(
                value, frame.image, (1, 2, 3), 4, frame=frame),
            operation='all recognition',
        )
        wait_until(lambda: bool(settled), 'Run All settlement after archive replacement failure')
        assert not window.operations.active
        assert window.session.result is outcome.result
    assert path.read_bytes() == old
    assert not list(path.parent.glob('.latest-run-all.zip.*'))
    assert 'replacement failed' in window.session_log.text()
    publish(window, 3)
    assert persistence.load_run_all(path)[0].image[0, 0, 0] == 3
    for invalid in (b'corrupt archive', None, b'unsupported'):
        if invalid is None:
            with ZipFile(path, 'w') as archive:
                archive.writestr('manifest.json', json.dumps({'version': persistence.VERSION}))
        elif invalid == b'unsupported':
            with ZipFile(path, 'w') as archive:
                archive.writestr('manifest.json', json.dumps({'version': 999}))
        else:
            path.write_bytes(invalid)
        restored = MainWindow()
        assert restored.session.frame is None and restored.session.result is None
        assert 'Could not restore Run All result' in restored.session_log.text()


def test_workspace_preference(window, monkeypatch):
    publish(window)
    path = window._saved_run_all
    saved = path.read_bytes()
    live = window.session.result
    recorder = window.history_recorder
    context = recorder.record_acquisition(window.session.frame, source_type='fixture',
                                          source_description='current image')
    controller = window.preferences_controller
    dialog = controller._dialog = controller._create_dialog()

    def edit(enabled, code):
        def execute():
            dialog.preserve_run_all.setChecked(enabled)
            return code
        monkeypatch.setattr(dialog, 'exec', execute)
        controller.edit_preferences()

    edit(False, QDialog.DialogCode.Rejected)
    assert path.exists() and controller.preserve_run_all_enabled()
    edit(False, QDialog.DialogCode.Accepted)
    assert not path.exists() and not controller.preserve_run_all_enabled()
    assert window.session.result is live and recorder.current_context is context
    publish(window, 1)
    assert not path.exists()
    # A stale archive (for example after a failed deletion) is ignored at startup.
    path.write_bytes(saved)
    assert MainWindow().session.result is None
    path.unlink()
    edit(True, QDialog.DialogCode.Accepted)
    assert not path.exists()
    publish(window, 2)
    assert path.exists()


@pytest.mark.parametrize('delivery', ['failed', 'cancelled', 'obsolete', 'partial'])
def test_run_all_delivery_leaves_previous_archive(window, monkeypatch, delivery):
    from concurrent.futures import CancelledError
    from recognition_lab.app.operations import Worker
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)

    publish(window, 1)
    prior = window._saved_run_all.read_bytes()
    frame, outcome = make_outcome(2)
    window.set_frame(frame)
    if delivery == 'partial':
        outcome = replace(outcome, numeric_results={}, numeric_errors={1: ('failed', 'fixture')})

    def work():
        if delivery == 'failed':
            raise RuntimeError('fixture failure')
        if delivery == 'cancelled':
            raise CancelledError()
        return outcome

    monkeypatch.setattr(Worker, 'start', lambda self: None)
    window.operations.start_worker(
        work, lambda value: window.recognition_controller.publish_complete(
            value, frame.image, (1, 2, 3), 4, frame=frame),
        operation='all recognition',
    )
    if delivery == 'obsolete':
        window.set_frame(make_outcome(3)[0])
    window.operations.worker.run()
    assert window._saved_run_all.read_bytes() == prior
    assert (window.session.result is outcome.result) == (delivery == 'partial')


def test_other_workflows_and_close_leave_archive(window):
    from recognition_lab.capture.frame import CaptureProvenance
    from recognition_lab.recognition.results import RecognitionResult

    frame, outcome = publish(window, 1)
    path = window._saved_run_all
    prior = path.read_bytes()
    selection = window.session.selection
    selection.select(selection.snapshot.geometry_id(0))
    window.solver_controller.run()
    wait_until(lambda: not window.operations.active, 'solver analysis')
    assert path.read_bytes() == prior

    # Use matching synthetic capture metadata to exercise the recapture state
    # transition without touching the desktop or opening a capture backend.
    mapped = replace(frame, capture=CaptureProvenance('MSS', (0, 0, *frame.size), None, False))
    window.set_frame(mapped)
    grid = replace(outcome.result.grids[0])
    standalone = RecognitionResult(detections=outcome.result.detections[:2], grids=[grid])
    window.recognition_controller.accept_result(standalone, selected_grid=grid)
    assert path.read_bytes() == prior
    recaptured = replace(mapped, image=np.full_like(mapped.image, 9),
                         capture=replace(mapped.capture, reuse_mss=True))
    window.session.refresh_frame(recaptured)
    window.refresh_snapshot()
    assert window.session.frame is recaptured and window.session.result.carried_geometry
    assert path.read_bytes() == prior

    window.clear_history()
    assert path.read_bytes() == prior
    assert window.close()
    assert path.read_bytes() == prior


@pytest.mark.parametrize('mode', ['current', 'legacy', 'invalid'])
def test_mss_reuse_provenance_in_saved_run(window, mode):
    from recognition_lab.capture.frame import CaptureProvenance

    frame, outcome = make_outcome()
    frame = replace(frame, capture=CaptureProvenance('MSS', (0, 0, *frame.size), None, True, True))
    window.set_frame(frame)
    window.recognition_controller.publish_complete(outcome, frame.image, (1, 2, 3), 4, frame=frame)
    path = window._saved_run_all
    with ZipFile(BytesIO(path.read_bytes())) as original:
        manifest = json.loads(original.read('manifest.json'))
        capture, = (entry[1] for entry in manifest['objects'] if entry[0] == 'CaptureProvenance')
        assert capture['reuse_mss'] is True
        assert set(capture) == {'backend', 'monitor', 'region', 'high_resolution', 'reuse_mss'}
        if mode != 'current':
            if mode == 'legacy':
                del capture['reuse_mss']
            else:
                capture['reuse_mss'] = 1
            with ZipFile(path, 'w') as modified:
                for name in original.namelist():
                    if name != 'manifest.json':
                        modified.writestr(name, original.read(name))
                modified.writestr('manifest.json', json.dumps(manifest))
    restored = MainWindow()
    try:
        if mode == 'invalid':
            assert restored.session.frame is None
            assert 'MSS reuse provenance must be a boolean' in restored.session_log.text()
        else:
            assert restored.session.frame.capture.reuse_mss is (mode == 'current')
        assert restored._mss_instance is None and not restored.reuse_mss.isChecked()
    finally:
        restored.close()


@pytest.mark.parametrize('damage', ['binding', 'image', 'array', 'numeric_missing', 'numeric_shape'])
def test_invalid_payload_never_installs_live(window, damage):
    publish(window)
    path = window._saved_run_all
    if damage == 'numeric_missing':
        saved_frame, result, cells, _, _ = persistence.load_run_all(path)
        with ZipFile(path, 'w') as modified:
            persistence._write(modified, saved_frame, result, cells, {}, 'no_model')
    else:
        _damage_payload(path, damage)
    restored = MainWindow()
    assert restored.session.frame is None and restored.session.result is None
    assert 'Could not restore Run All result' in restored.session_log.text()


def _damage_payload(path, damage):
    with ZipFile(BytesIO(path.read_bytes())) as original, ZipFile(path, 'w') as modified:
        manifest = json.loads(original.read('manifest.json'))
        if damage == 'binding':
            geometry = next(entry[1] for entry in manifest['objects'] if entry[0] == 'GeometryResult')
            geometry['detection_index'] = 1
        if damage == 'numeric_shape':
            inference = next(entry[1] for entry in manifest['objects'] if entry[0] == 'NumericInference')
            _, index = inference['frame_logits']
            wrong = BytesIO()
            np.save(wrong, np.zeros((20, 1), dtype=np.float32), allow_pickle=False)
            modified.writestr(f'{index}.npy', wrong.getvalue())
        modified.writestr('manifest.json', json.dumps(manifest))
        broken_suffix = {'image': '.png', 'array': '.npy'}.get(damage)
        for name in original.namelist():
            if name not in modified.namelist():
                modified.writestr(name, b'truncated' if broken_suffix and name.endswith(broken_suffix)
                                  else original.read(name))


@pytest.mark.parametrize('fails', [False, True])
def test_standalone_replacement_releases_restored_entries(window, monkeypatch, fails):
    publish(window)
    archive = window._saved_run_all.read_bytes()
    restored = MainWindow()
    controller = restored.recognition_controller
    selection = restored.session.selection
    result = restored.session.result
    first, second = (selection.snapshot.geometry_id(index) for index in (0, 1))
    original_cell = selection.cell_result_for(first)
    other_cell = selection.cell_result_for(second)
    original_numeric = selection.numeric_results[1]

    pipeline = restored.pipeline
    pipeline.yolo = pipeline.phase = pipeline.cell = pipeline.numeric = object()
    pipeline.yolo_id, pipeline.phase_id, pipeline.cell_id, pipeline.numeric_id = 1, 2, 3, 4
    pipeline.yolo_identity = SimpleNamespace(sha256='different')
    assert not pipeline.geometry_is_current(result)
    selection.select(selection.snapshot.detection_id(1))
    assert 'a current detection result' in controller.numeric_prerequisites()
    assert selected_numeric_result(restored.session, pipeline) is original_numeric
    pipeline.yolo_identity = SimpleNamespace(sha256='detector-hash')
    pipeline.phase_identity = SimpleNamespace(sha256='geometry-hash')
    controller.model_changed(SimpleNamespace(key='phase', changed=True))
    assert selection.cell_result_for(first) is original_cell

    pending = []
    monkeypatch.setattr(controller, '_start_recognition', lambda fn, done, **kwargs: pending.append(done))
    selection.select(first)
    controller.run_cells()
    assert first not in selection._restored_cells
    if fails:
        selection.fail_cells(first, 'fixture failure')
        assert selection.cell_result_for(first) is None
    else:
        pending.pop()(replace(original_cell, model_id=pipeline.cell_id))
        assert selection.cell_result_for(first) is not original_cell
        assert not selection.is_restored_cell(first, selection.cell_result_for(first))
    assert selection.cell_result_for(second) is other_cell

    selection.select(selection.snapshot.detection_id(1))
    controller.run_numeric()
    if fails:
        controller._numeric_failure_handler('fixture failure', 'details')
        assert selected_numeric_result(restored.session, pipeline) is None
    else:
        pending.pop()(replace(original_numeric, source_result=result))
        assert selected_numeric_result(restored.session, pipeline) is not original_numeric
    assert 1 not in selection._restored_numerics
    assert restored._saved_run_all.read_bytes() == archive
    restored.set_frame(make_outcome(3)[0])
    assert not selection._restored_cells and not selection._restored_numerics
    assert not selection.showing_restored_result


def test_geometry_update_keeps_restored_numeric_binding(window):
    from recognition_lab.recognition.results import RecognitionResult

    publish(window)
    restored = MainWindow()
    selection = restored.session.selection
    numeric = selection.numeric_results[1]
    result = restored.session.result
    controller = restored.recognition_controller
    controller.models_unloaded()
    assert restored.session.result is result
    assert selection.cell_results()

    updated = RecognitionResult(grids=[replace(grid) for grid in result.grids])
    updated.reuse_detection(result.detection_result)
    controller.accept_result(updated, geometry_update=True)
    assert not selection._restored_cells and not selection.cell_results()
    selection.select(selection.snapshot.detection_id(1))
    assert selected_numeric_result(restored.session, restored.pipeline) is numeric
    assert numeric.evidence.detection is updated.detection_result
    controller.invalidate_model_results('numeric')
    assert selected_numeric_result(restored.session, restored.pipeline) is numeric
    restored.set_frame(make_outcome(4)[0])
    assert not selection._restored_numerics and not selection.numeric_results


@pytest.mark.parametrize('matches', [0, 1, 2])
def test_restored_qt_monitor_requires_unique_display(window, monkeypatch, matches):
    from PySide6.QtCore import QRect
    from recognition_lab.capture import screen
    from recognition_lab.capture.coordinate_verification import DisplayConfiguration, ScreenInfo, validate_primary_mapping
    from recognition_lab.capture.frame import CaptureProvenance

    class Display:
        def geometry(self):
            return QRect(0, 0, 200, 200)

        def name(self):
            return 'Saved display'

        def devicePixelRatio(self):
            return 1.

    repeats = [Display() for _ in range(matches)]
    monkeypatch.setattr(screen, 'QGuiApplication', SimpleNamespace(screens=lambda: repeats))
    frame, outcome = make_outcome()
    metadata = replace(frame.metadata, monitor_name='Saved display', monitor_bounds=(0, 0, 200, 200), display_dpr=1.)
    frame = replace(frame, capture=CaptureProvenance('Qt', 999, None, False), metadata=metadata)
    window.set_frame(frame)
    window.recognition_controller.publish_complete(outcome, frame.image, (1, 2, 3), 4, frame=frame)
    restored, *_ = persistence.load_run_all(window._saved_run_all, rebind_frame=screen.rebind_restored_capture)
    np.testing.assert_array_equal(restored.image, frame.image)
    assert restored.mapping == frame.mapping
    identity = screen.screen_token(repeats[0]) if repeats else 123
    configuration = DisplayConfiguration(identity, (ScreenInfo(identity, 'Saved display', (0, 0, 200, 200), 1.),))
    if matches == 1:
        assert restored.capture.monitor == identity
        validate_primary_mapping(restored, configuration, (200, 200))
    else:
        assert restored.capture.monitor is None
        with pytest.raises(ValueError, match='primary monitor'):
            validate_primary_mapping(restored, configuration, (200, 200))


@pytest.mark.parametrize('loaded', [True, False])
def test_startup_model_load_keeps_restored_evidence(window, monkeypatch, loaded):
    from recognition_lab.models import lifecycle_controller

    publish(window)
    restored = MainWindow()
    selection = restored.session.selection
    identity = selection.snapshot.geometry_id(0)
    cell = selection.cell_result_for(identity)
    numeric = selection.numeric_results[1]
    calls = []
    checkpoint = restored._saved_run_all.parent / 'cell.pt'
    checkpoint.touch()
    monkeypatch.setattr(restored.configuration_controller, 'configured_path',
                        lambda key: checkpoint if key == 'cell' else None)

    def load(pipeline, configurations, progress, **kwargs):
        calls.append(configurations)
        if loaded:
            pipeline.cell = SimpleNamespace(spec=SimpleNamespace(architecture='fixture'),
                                            model=torch.nn.Linear(1, 1), metadata={})
            pipeline.cell_id = 3
        return [SimpleNamespace(key='cell', changed=True, load='loaded' if loaded else 'failed',
                                preparation='skipped', error=None if loaded else 'fixture failure', detail='')]

    monkeypatch.setattr(lifecycle_controller, 'load_configured', load)
    monkeypatch.setattr(lifecycle_controller, 'summary', lambda *args: '')
    restored.show()
    wait_until(lambda: bool(calls) and not restored.operations.active, 'automatic model load settlement')
    assert selection.cell_result_for(identity) is cell
    selection.select(selection.snapshot.detection_id(1))
    assert selected_numeric_result(restored.session, restored.pipeline) is numeric
    assert restored.close()


def test_restored_original_mine_count(window):
    frame, outcome = make_outcome()
    result = outcome.result
    result.grids.pop()
    result.detections[2] = Detection('game_region', .9, (0, 0, 200, 200))
    result.detections[1] = replace(result.detections[1], name='mine_counter')
    numeric = outcome.numeric_results[1]
    numeric = replace(numeric, detection=result.detections[1],
                      inference=numeric_inference(numeric.crop_image, numeric.inference.input_image, '002'))
    outcome = replace(outcome, cell_results={0: outcome.cell}, numeric_results={1: numeric})
    window.set_frame(frame)
    window.recognition_controller.publish_complete(outcome, frame.image, (1, 2, 3), 4, frame=frame)
    restored = MainWindow()
    selection = restored.session.selection
    selection.select(selection.snapshot.geometry_id(0))
    count = restored.session.selected_mine_count()
    assert count.total == 2 + count.placed_flags
    assert count.numeric is selection.numeric_results[1].evidence
    assert count.original_cell is selection.cell_result.evidence
    restored.close()
