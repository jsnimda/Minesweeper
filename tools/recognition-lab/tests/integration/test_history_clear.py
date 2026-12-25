import pytest

from recognition_lab.execution import Lifecycle
from recognition_lab.recognition.results import RecognitionResult
from tests.integration.test_gameplay_workflow import game, wait_for_gameplay
from tests.integration.test_capture_continuation import window
from tests.integration.test_recognition_history import prepare, recognition_executions
from tests.support.operations import deliver


def test_clear_preserves_live_state_and_solver_resumes(app, game):
    w = game.window
    recorder = w.history_recorder
    old = recorder.record_capture(w.session.frame, region=False)
    w.solver_controller.run()
    deliver(app, w.operations)
    store = recorder.repository.store
    previous, = store.children(old.id)
    deleted = (old.id, previous.id, *[a.id for a in store.input_artifacts(previous.id)],
               *[a.id for a in store.output_artifacts(previous.id)])
    detection = w.session.result.detection_result
    frame, recognition, solver = w.session.frame, w.session.selection.cell_result, w.solver_controller.current_result
    models = w.pipeline.model_ids()
    viewport = w.canvas.transform
    w.clear_history()
    assert (w.session.frame, w.session.selection.cell_result, w.solver_controller.current_result) == (frame, recognition, solver)
    assert w.session.frame.capture is frame.capture and w.pipeline.model_ids() == models
    assert w.canvas.transform == viewport and recorder.current_context is None
    for identity in deleted:
        with pytest.raises(KeyError):
            store.get(identity)
    w.solver_controller.run()
    deliver(app, w.operations)
    context = recorder.current_context
    execution, = store.children(context.id)
    assert context.id != old.id and execution.status == Lifecycle.COMPLETED
    assert store.input_artifacts(execution.id) and store.output_artifacts(execution.id)
    link, = execution.recognition_results
    assert link.source_id == store.initial_artifacts(context.id)[0].id
    assert recorder.repository.source(link.source_id) is frame
    assert recorder.repository.payload(link.source_id) is frame.image
    assert {store.get(key).artifact_type for key in link.artifact_ids} == {
        'recognition_detection', 'recognition_geometry', 'recognition_cells', 'solver_input', 'solver_result'}
    retained, = (a for a in store.input_artifacts(execution.id) if a.artifact_type == 'recognition_detection')
    assert retained.producer_id is None
    assert recorder.repository.payload(retained.id) is w.session.result.detection_result is detection
    assert not ({link.source_id, *link.artifact_ids} & set(deleted))
    assert all(a.input_context_id == context.id and a.id not in deleted
               for a in (*store.initial_artifacts(context.id), *store.input_artifacts(execution.id), *store.output_artifacts(execution.id)))
    w.clear_history()


def test_recognition_resumes_after_clear(app, window, tmp_path):
    recorder, context = prepare(window, tmp_path)
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    old_execution, = recognition_executions(recorder.repository.store, context)
    live = window.live_performance
    image = window.session.frame.image
    acquisition = live.operation_for(image)
    acquisition_root = window.performance_panel._roots[0]
    window.clear_history()
    assert live.operation_for(image) == acquisition
    assert window.performance_panel._roots[0] == acquisition_root
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    new_context = recorder.current_context
    execution, = recorder.repository.store.children(new_context.id)
    assert new_context.id != context.id and execution.id != old_execution.id
    assert execution.status == Lifecycle.COMPLETED
    assert int(execution.readable_id[1:]) > int(old_execution.readable_id[1:])
    assert recorder.repository.store.input_artifacts(execution.id)[0].input_context_id == new_context.id
    assert window.performance_panel._roots[0] == acquisition_root
    assert window.performance_panel._roots[1].label == f'Detection · {execution.readable_id}'
    window.clear_history()


def test_gameplay_resumes_after_clear(app, game):
    w = game.window
    recorder = w.history_recorder
    old = recorder.record_capture(w.session.frame, region=False)
    w.solver_controller.run()
    deliver(app, w.operations)
    live = w.solver_controller.current_result
    w.clear_history()
    assert w.solver_controller.current_result is live
    w.gameplay_controller.start()
    wait_for_gameplay(w)
    context = recorder.current_context
    execution, = recorder.repository.store.children(context.id)
    assert context.id != old.id and execution.status == Lifecycle.COMPLETED
    outputs = recorder.repository.store.execution_output_artifacts(execution.id)
    assert {artifact.artifact_type for artifact in outputs} >= {'gameplay_recapture', 'solver_result'}
    before, after = execution.recognition_results
    assert before.source_id == recorder.repository.store.initial_artifacts(context.id)[0].id
    assert all(recorder.repository.store.get(key).input_context_id == context.id
               for key in (*before.artifact_ids, after.source_id, *after.artifact_ids))
    repo = recorder.repository
    store = repo.store
    before_refs = {store.get(key).artifact_type: store.get(key) for key in before.artifact_ids}
    after_refs = {store.get(key).artifact_type: store.get(key) for key in after.artifact_ids}
    retained = before_refs['solver_result']
    assert retained.producer_id is None
    assert repo.payload(retained.id) is live.evidence
    assert repo.payload(before_refs['solver_input'].id) is live.logical_board
    assert repo.solver_sources(retained.id) == (before_refs['solver_input'].id, before_refs['recognition_cells'].id)
    assert repo.payload(before_refs['recognition_cells'].id) is live.evidence.cell
    sources = (before_refs['recognition_cells'].id,
               *repo.cell_sources(before_refs['recognition_cells'].id))
    assert w.gameplay_controller.history._retain_solver(live, context.id, sources) == (
        before_refs['solver_input'].id, retained.id)
    after_evidence = repo.payload(after_refs['solver_result'].id)
    assert after_evidence is w.solver_controller.current_result.evidence
    assert after_evidence.cell.source is repo.source(after.source_id)
    assert after_evidence.cell is not live.evidence.cell
    plan = next(ref for ref in outputs if ref.artifact_type == 'gameplay_plan')
    assert repo.gameplay_decision(plan.id)[1] is live.evidence
    assert w.history_panel.select_record((execution.id, 'before'))
    assert w.history_viewer.solver.evidence is live.evidence
    w.clear_history()


def test_clear_rejected_for_running_and_queued_work(app, game, monkeypatch):
    from recognition_lab.app import gameplay_controller
    w = game.window
    w.history_recorder.record_capture(w.session.frame, region=False)
    w.solver_controller.run()
    with pytest.raises(ValueError, match='active or queued'):
        w.clear_history()
    deliver(app, w.operations)
    pending = []
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda delay, callback: pending.append(callback))
    w.gameplay_controller.start()
    with pytest.raises(ValueError, match='active or queued'):
        w.clear_history()
    w.gameplay_controller.cancel()
    w.clear_history()


def test_failed_cancelled_and_rejected_recognition_can_clear(app, window, tmp_path, monkeypatch):
    from recognition_lab.app import main_window as ui
    from recognition_lab.capture.frame import Frame
    import numpy as np

    recorder, context = prepare(window, tmp_path)
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: None)
    window.recognition_controller.run('geometry')
    assert recognition_executions(recorder.repository.store, context) == ()
    def fail(*args):
        raise ValueError('failure')
    window.pipeline.detect = fail
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo')
    window.set_frame(Frame(np.ones((20, 32, 3), dtype=np.uint8), None, 'replacement'))
    deliver(app, window.operations)
    assert [item.status for item in recognition_executions(recorder.repository.store, context)] == [Lifecycle.FAILED, Lifecycle.COMPLETED]
    window.clear_history()


def test_geometry_after_clear_reuses_detection_without_recreating_its_execution(app, window, tmp_path):
    from recognition_lab.recognition.results import Detection

    recorder, context = prepare(window, tmp_path)
    repo, store = recorder.repository, recorder.repository.store
    attempts = []

    def detect(*args):
        attempts.append('inference')
        return RecognitionResult([Detection('grid', .9, (1.25, 2.5, 10, 12), 1)])

    window.pipeline.detect = detect
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    original, = recognition_executions(store, context)
    old_ref, = store.output_artifacts(original.id)
    detection = window.session.result.detection_result
    assert repo.payload(old_ref.id) is detection
    window.clear_history()

    def geometry(image, previous, settings):
        assert image is detection.source.image
        assert previous.detections is detection.detections
        return RecognitionResult()

    window.pipeline.phase = object()
    window.pipeline.geometry = geometry
    for _ in range(2):
        window.recognition_controller.run('geometry')
        deliver(app, window.operations)
    assert attempts == ['inference']
    first, second = store.children(recorder.current_context.id)
    assert first.name == second.name == 'geometry recognition'
    retained, = (a for a in store.input_artifacts(first.id) if a.artifact_type == 'recognition_detection')
    assert retained.producer_id is None and retained in store.input_artifacts(second.id)
    assert repo.payload(retained.id) is window.session.result.detection_result is detection
    for execution in (first, second):
        link, = execution.recognition_results
        assert retained.id in link.artifact_ids and old_ref.id not in link.artifact_ids
    with pytest.raises(KeyError):
        store.get(original.id)


def test_solver_and_gameplay_retain_numeric_only_for_compatible_display(app, game):
    from tests.support.numeric import numeric_inference, numeric_value
    from dataclasses import replace

    w = game.window
    recorder = w.history_recorder
    repo, store = recorder.repository, recorder.repository.store
    frame, result = w.session.frame, w.session.result
    w.pipeline.numeric, w.pipeline.numeric_id = object(), 4
    value = numeric_value(frame.image, result, 1, '007')
    value = replace(value, inference=numeric_inference(value.crop_image, value.inference.input_image, '007'))
    evidence = value.publish(frame)
    w.session.selection.numeric_results[1] = value
    recorder.record_capture(frame, region=False)
    w.clear_history()
    assert w.session.selection.numeric_results[1].evidence is evidence

    w.solver_controller.run()
    deliver(app, w.operations)
    context = recorder.current_context
    solver, = store.children(context.id)
    linked, = solver.recognition_results
    numeric, = (store.get(key) for key in linked.artifact_ids if store.get(key).artifact_type == 'recognition_numeric')
    assert numeric.producer_id is None
    assert repo.payload(numeric.id) is evidence
    assert numeric not in store.input_artifacts(solver.id)
    assert w.solver_controller.current_result.logical_board.total_mines is None

    w.gameplay_controller.start()
    wait_for_gameplay(w)
    execution = store.children(context.id)[-1]
    before, after = execution.recognition_results
    assert numeric.id in before.artifact_ids
    assert all(store.get(key).artifact_type != 'recognition_numeric' for key in after.artifact_ids)
    assert not w.session.selection.numeric_results


@pytest.mark.parametrize('play', [False, True])
def test_counter_survives_clear_and_recapture(app, game, play):
    from recognition_lab.recognition.results import Detection
    from tests.integration.test_gameplay_workflow import board
    from tests.support.cells import grids_result, publish, recognition
    from tests.support.numeric import numeric_value

    w = game.window
    frame = w.session.frame
    prediction = board(game.states)
    result = grids_result(prediction)
    result.detections.extend([Detection('game_region', .9, (0, 0, 16, 12)),
                              Detection('mine_counter', .9, (0, 0, 2, 2))])
    w.recognition_controller.accept_result(result)
    selection = w.session.selection
    selection.select(selection.snapshot.geometry_id(0))
    publish(selection, recognition(frame.image, result, result.grids[0], prediction))
    w.pipeline.numeric, w.pipeline.numeric_id = object(), 4
    value = numeric_value(frame.image, result, 3, '1')
    value.publish(frame)
    selection.set_numeric_result(3, value)
    w.history_recorder.record_capture(frame, region=False)
    w.clear_history()
    w.solver_controller.run()
    deliver(app, w.operations)
    before = w.solver_controller.current_result.evidence
    assert before.mine_count.numeric is value.evidence and before.logical_board.total_mines == 1
    game.states[0][0] = 'flag'
    if play:
        w.gameplay_controller.start()
    else:
        w.gameplay_controller.start_refresh()
    wait_for_gameplay(w)
    after = w.solver_controller.current_result.evidence
    assert after.logical_board.total_mines == 1 and after.logical_board.cells[0][0] == -1
    assert after.mine_count.carried and not before.mine_count.carried
    assert before.mine_count.total == 1
    assert after.mine_count.numeric is value.evidence and after.mine_count.placed_flags == 0
    assert after.mine_count.original_cell is before.cell
    assert not selection.numeric_results
    repo = w.history_recorder.repository
    execution = repo.store.children(w.history_recorder.current_context.id)[-1]
    for role, expected in [('before', before), ('after', after)]:
        assert w.history_panel.select_record((execution.id, role))
        assert w.history_viewer.solver.evidence is expected
        for key in ('total', 'counter', 'flags'):
            row = w.solver_dashboard.fields[key]
            assert row.text(1) == ('0' if key == 'flags' else '1')
            assert ('recapture' in row.toolTip(1) or 'not a current-frame' in row.toolTip(1)) == expected.mine_count.carried
    w.history_panel.return_to_live()
    assert 'carried across recapture' in w.solver_dashboard.fields['total'].toolTip(1)
    w.clear_history()
    w.gameplay_controller.start_refresh()
    wait_for_gameplay(w)
    assert w.solver_controller.current_result.evidence.mine_count == after.mine_count
    controller = w.gameplay_controller
    assert controller._mine_count is controller._solver_request is controller.result is None
    w.solver_dashboard.use_global_mine_count.setChecked(False)
    w.solver_controller.run()
    deliver(app, w.operations)
    for key in ('total', 'counter', 'flags'):
        row = w.solver_dashboard.fields[key]
        assert row.text(1) == 'Unavailable' and 'disabled' in row.toolTip(1)
    w.solver_dashboard.use_global_mine_count.setChecked(True)
    w.solver_controller.run()
    deliver(app, w.operations)
    assert w.solver_controller.current_result.evidence.mine_count == after.mine_count
    assert 'carried across recapture' in w.solver_dashboard.fields['total'].toolTip(1)
    import gc
    import weakref

    numeric_ref = weakref.ref(value.evidence)
    cell_ref = weakref.ref(before.cell)
    w.clear_history()
    w.set_frame(None)
    del before, after, expected, value, execution, repo
    gc.collect()
    assert numeric_ref() is cell_ref() is None
