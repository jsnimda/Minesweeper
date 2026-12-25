from dataclasses import replace
from threading import Event, get_ident

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt

from recognition_lab.execution import Lifecycle
from tests.integration.test_capture_continuation import window
from tests.integration.test_gameplay_workflow import board, game, set_analysis, wait_for_gameplay
from tests.support.qt import wait_until


def context_for(game):
    recorder = game.window.history_recorder
    return recorder.record_capture(game.window.session.frame, region=False)


def record_for(game, context):
    repo = game.window.history_recorder.repository
    execution, = repo.store.children(context.id)
    artifacts = {item.artifact_type: item for item in repo.store.execution_output_artifacts(execution.id)}
    return repo, execution, artifacts


def stages_for(repo, execution, status):
    iteration, = repo.store.children(execution.id)
    assert iteration.readable_id.startswith('I')
    assert iteration.status == status and iteration.duration_ns is not None
    operations = repo.store.children(iteration.id)
    assert all(op.iteration_id == iteration.id and op.execution_id == execution.id
               and op.readable_id.startswith('OP') and op.duration_ns is not None for op in operations)
    return operations


def test_single_step_records_plan_report_and_results(app, game):
    context = context_for(game)
    original = game.window.session.frame
    game.window.gameplay_controller.start()
    wait_for_gameplay(game.window)
    repo, execution, artifacts = record_for(game, context)
    assert execution.status == Lifecycle.COMPLETED and execution.duration_ns is not None
    assert execution.configuration.values['workflow'] == 'single_step'
    assert execution.configuration.values['capture']['backend'] == 'MSS'
    assert execution.configuration.values['solver']['mode']
    assert execution.configuration.values['recognition']['cell']
    before, after = execution.recognition_results
    assert repo.source(before.source_id) is original
    assert repo.source(after.source_id) is game.window.session.frame
    assert repo.source(after.source_id) is not original
    assert repo.payload(artifacts['gameplay_plan'].id)['actions'] == ({'kind': 'reveal', 'cell': (0, 1)},)
    report = repo.payload(artifacts['gameplay_execution_report'].id)
    assert report['completed'] == ({'kind': 'reveal', 'cell': (0, 1)},) and report['finished']
    assert report['actions'][0]['dispatched_desktop'] == (8, 4)
    plan = repo.payload(artifacts['gameplay_plan'].id)
    inputs = plan['decision_inputs']
    assert repo.payload(inputs['detection']).source is original
    assert repo.payload(inputs['geometry']) is game.window.session.result.geometry_evidence
    assert inputs['observation'] == before.source_id
    before_cell = repo.payload(inputs['recognition'])
    assert before_cell is game.initial.evidence
    assert before_cell.source is original
    assert inputs['solver_input'] is inputs['solver_result'] is None
    assert {'gameplay_recapture', 'recognition_cells', 'solver_result'} <= artifacts.keys()
    stages = stages_for(repo, execution, Lifecycle.COMPLETED)
    assert [op.name for op in stages] == ['Mouse execution', 'Recapture', 'Cell recognition', 'Solver analysis']
    assert all(op.status == Lifecycle.COMPLETED for op in stages)
    for op, kind in zip(stages, ('gameplay_execution_report', 'gameplay_recapture', 'recognition_cells', 'solver_result')):
        assert artifacts[kind] in repo.store.output_artifacts(op.id)
        assert artifacts[kind].producer_id == op.id
        occurrence = op.occurrence.occurrence
        assert op.started_ns <= occurrence.start_ns <= occurrence.end_ns <= op.finished_ns
        assert (occurrence.thread_id == get_ident()) == (op.name == 'Recapture')
    assert repo.store.output_artifacts(execution.id) == (artifacts['gameplay_plan'],)
    timing, = repo.store.events(execution.id)
    assert timing.event_type == 'gameplay_timing' and 'Scheduled waiting:' in timing.detail
    assert np.array_equal(repo.payload(artifacts['gameplay_recapture'].id), game.pixels)
    assert game.window.history_recorder.current_context.id == context.id
    assert len(repo.store.children(repo.session.id)) == 1


def test_recapture_analyze_has_no_actions(app, game):
    context = context_for(game)
    game.window.gameplay_controller.start_refresh()
    wait_for_gameplay(game.window)
    repo, execution, artifacts = record_for(game, context)
    assert execution.status == Lifecycle.COMPLETED
    assert execution.configuration.values['workflow'] == 'recapture_analyze'
    assert {'gameplay_recapture', 'recognition_cells', 'solver_result'} <= artifacts.keys()
    assert 'gameplay_plan' not in artifacts and 'gameplay_execution_report' not in artifacts
    stages = stages_for(repo, execution, Lifecycle.COMPLETED)
    assert [op.name for op in stages] == ['Recapture', 'Cell recognition', 'Solver analysis']
    assert not game.mouse.clicks and game.window.history_recorder.current_context.id == context.id


def test_partial_failure_keeps_report_and_recapture(app, game, monkeypatch):
    context = context_for(game)
    def fail(*args):
        raise RuntimeError('recognition failed')
    monkeypatch.setattr(game.window.pipeline, 'recognize_cells', fail)
    game.window.gameplay_controller.start()
    wait_for_gameplay(game.window)
    repo, execution, artifacts = record_for(game, context)
    assert execution.status == Lifecycle.FAILED and 'recognition failed' in execution.outcome.detail
    assert {'gameplay_plan', 'gameplay_execution_report', 'gameplay_recapture'} <= artifacts.keys()
    assert len(repo.payload(artifacts['gameplay_execution_report'].id)['completed']) == 1
    assert 'recognition_cells' not in artifacts
    stages = stages_for(repo, execution, Lifecycle.FAILED)
    assert [op.status for op in stages] == [Lifecycle.COMPLETED, Lifecycle.COMPLETED, Lifecycle.FAILED]
    assert stages[-1].occurrence is not None


@pytest.mark.parametrize('failure', ['plan', 'board', 'analysis', 'cell', 'incompatible'])
def test_recording_failure_does_not_disrupt_workflow(app, game, monkeypatch, failure):
    context = context_for(game)
    w = game.window
    repo = w.history_recorder.repository
    history = w.gameplay_controller.history
    messages = []
    monkeypatch.setattr(history, 'log_event', lambda *args: messages.append(args))
    monkeypatch.setattr(w, 'log_event', lambda *args: messages.append(args))

    def fail(*args, **kwargs):
        raise ValueError('recording failed')

    if failure == 'plan':
        monkeypatch.setattr(repo, 'record_gameplay_plan', fail)
    elif failure == 'board':
        monkeypatch.setattr(repo, 'record_solver_input', fail)
    elif failure == 'analysis':
        monkeypatch.setattr(repo, 'record_solver', fail)
    elif failure == 'cell':
        original = w.recognition_history.record_cells

        def fail_after(*args, **kwargs):
            if kwargs.get('producer') is not None:
                fail()
            return original(*args, **kwargs)

        monkeypatch.setattr(w.recognition_history, 'record_cells', fail_after)
    else:
        original = repo.record_solver

        def incompatible(context_id, evidence, board_id, cell_id, **kwargs):
            different = replace(evidence.logical_board)
            wrong = repo.record_solver_input(context_id, different)
            return original(context_id, evidence, wrong.id, cell_id, **kwargs)

        monkeypatch.setattr(repo, 'record_solver', incompatible)

    w.gameplay_controller.start()
    wait_for_gameplay(w)
    _, execution, artifacts = record_for(game, context)
    assert execution.status == Lifecycle.COMPLETED
    assert len(stages_for(repo, execution, Lifecycle.COMPLETED)) == 4
    assert history._job is history._iteration is history._operation is None
    assert len(game.mouse.clicks) == 1 and w.solver_controller.current_result is not None
    assert {'gameplay_execution_report', 'solver_trace'} <= artifacts.keys()
    assert any(args[:2] == ('error', 'history') and 'Gameplay recording failed' in args[2]
               for args in messages)
    _, after = execution.recognition_results
    assert after.disposition == ('accepted' if failure == 'plan' else 'partial')
    if failure in ('plan', 'cell'):
        solver = artifacts['solver_result']
        assert repo.payload(solver.id) is w.solver_controller.current_result.evidence
        board_id, cell_id = repo.solver_sources(solver.id)
        assert repo.payload(board_id) is w.solver_controller.current_result.logical_board
        assert (cell_id is None) == (failure == 'cell')
        if failure == 'cell':
            assert solver.id in after.artifact_ids
            assert w.history_panel.select_record((execution.id, 'after'))
            assert w.history_viewer.solver is None
    else:
        assert 'solver_result' not in artifacts


def test_cancelled_before_batch_keeps_plan_and_report(app, game, monkeypatch):
    from recognition_lab.app import gameplay_controller
    context = context_for(game)
    pending = []
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda delay, callback: pending.append(callback))
    game.window.gameplay_controller.start()
    game.window.gameplay_controller.cancel()
    repo, execution, artifacts = record_for(game, context)
    assert execution.status == Lifecycle.CANCELLED
    assert repo.payload(artifacts['gameplay_execution_report'].id)['cancelled']
    assert not repo.payload(artifacts['gameplay_execution_report'].id)['completed']
    assert 'gameplay_plan' in artifacts and 'gameplay_recapture' not in artifacts
    assert not game.mouse.clicks
    assert stages_for(repo, execution, Lifecycle.CANCELLED) == ()
    properties = game.window.history_inspector.properties
    original_payload = repo.payload

    def aggregate_only(identity):
        value = original_payload(identity)
        return dict(value, actions=()) if identity == artifacts['gameplay_execution_report'].id else value

    with monkeypatch.context() as patch:
        patch.setattr(repo, 'payload', aggregate_only)
        game.window.history_inspector.set_record(execution)
        batch = next(properties.topLevelItem(i) for i in range(properties.topLevelItemCount())
                     if properties.topLevelItem(i).text(0) == 'Mouse batch')
        details = {batch.child(i).text(0): batch.child(i).text(1) for i in range(batch.childCount())}
        assert details['Cancelled'] == 'True'
        assert details['Individual outcomes'] == 'Unavailable'
    before = repo.store.events(execution.id)
    pending[0]()
    assert repo.store.get(execution.id) == execution and repo.store.events(execution.id) == before


def test_no_context_does_not_block_refresh(app, game):
    recorder = game.window.history_recorder
    assert recorder.current_context is None
    game.window.gameplay_controller.start_refresh()
    wait_for_gameplay(game.window)
    assert game.window.solver_controller.current_result is not None
    assert recorder.repository.store.children(recorder.repository.session.id) == ()


@pytest.mark.parametrize(('failure', 'expected_names', 'outputs', 'detail'), [
    ('capture', ('Recapture',), set(), 'capture failed'),
    ('mapping', ('Recapture',), {'gameplay_recapture'}, 'mapping changed'),
    ('recognition', ('Recapture', 'Cell recognition'), {'gameplay_recapture'}, 'recognition is obsolete'),
    ('solver', ('Recapture', 'Cell recognition', 'Solver analysis'),
     {'gameplay_recapture', 'recognition_cells'}, 'solver failed'),
    ('solver_rejection', ('Recapture', 'Cell recognition', 'Solver analysis'),
     {'gameplay_recapture', 'recognition_cells'}, 'analysis is obsolete'),
])
def test_refresh_stage_failure_preserves_prior_evidence(app, game, monkeypatch, failure, expected_names, outputs, detail):
    from recognition_lab.app import gameplay_controller, main_window

    context = context_for(game)
    w = game.window

    def fail_capture(*args):
        raise RuntimeError('capture failed')

    def fail_solver(*args):
        raise RuntimeError('solver failed')

    if failure == 'capture':
        monkeypatch.setattr(main_window, 'capture_frame', fail_capture)
    elif failure == 'mapping':
        capture = main_window.capture_frame

        def incompatible(*args):
            frame = capture(*args)
            return replace(frame, mapping=replace(frame.mapping, origin_x=1))

        monkeypatch.setattr(main_window, 'capture_frame', incompatible)
    elif failure == 'recognition':
        monkeypatch.setattr(w.session.selection, 'publish_cell_result', lambda *args: False)
    elif failure == 'solver':
        monkeypatch.setattr(gameplay_controller, '_analyze_request', fail_solver)
    else:
        analyze = gameplay_controller._analyze_request
        monkeypatch.setattr(gameplay_controller, '_analyze_request',
                            lambda request: replace(analyze(request), request=replace(request)))

    w.gameplay_controller.start_refresh()
    wait_for_gameplay(w)
    repo, execution, artifacts = record_for(game, context)
    assert execution.status == Lifecycle.FAILED and detail in execution.outcome.detail
    if 'gameplay_recapture' in outputs:
        outputs.add('gameplay_capture_metadata')
    if 'recognition_cells' in outputs:
        outputs.add('gameplay_recognition_binding')
    assert set(artifacts) == outputs
    before, *after_links = execution.recognition_results
    assert before.role == 'before' and before.source_id == repo.store.initial_artifacts(context.id)[0].id
    if failure == 'capture':
        assert not after_links
    else:
        after, = after_links
        assert after.role == 'after' and after.disposition == 'partial'
        assert after.source_id == artifacts['gameplay_recapture'].id
        if 'recognition_cells' in outputs:
            assert artifacts['recognition_cells'].id in after.artifact_ids
        else:
            assert not after.artifact_ids
    if failure == 'mapping':
        accepted = w.history_recorder.image_for_frame(w.session.frame)
        assert accepted.id == repo.store.initial_artifacts(context.id)[0].id
        assert accepted.id != artifacts['gameplay_recapture'].id
    stages = stages_for(repo, execution, Lifecycle.FAILED)
    assert tuple(op.name for op in stages) == expected_names
    assert all(op.status == Lifecycle.COMPLETED for op in stages[:-1])
    assert stages[-1].status == Lifecycle.FAILED and detail in stages[-1].outcome.detail
    viewer = w.history_viewer
    panel = w.history_panel
    assert panel.select_record(execution.id)
    assert (execution.id, 'before') in panel.items
    assert ((execution.id, 'after') in panel.items) == bool(after_links)
    initial = repo.store.initial_artifacts(context.id)[0]
    expected = artifacts.get('gameplay_recapture', initial)
    assert viewer._image_key[0] == expected.id and viewer.solver is None
    if failure == 'mapping':
        viewer.select(stages[0].id)
        assert viewer._image_key[0] == artifacts['gameplay_recapture'].id
        assert 'Rejected' in w.content_label.text()
    panel.return_to_live()
    assert w.solver_controller.current_result is None


def test_partial_mouse_failure_records_completed_action(app, game, monkeypatch):
    context = context_for(game)
    set_analysis(game.window, safe=((0, 1), (0, 2)))
    click = game.mouse.click

    def fail_second(**kwargs):
        if game.mouse.clicks:
            raise RuntimeError('second click failed')
        click(**kwargs)

    monkeypatch.setattr(game.mouse, 'click', fail_second)
    game.window.gameplay_controller.start()
    wait_for_gameplay(game.window)
    repo, execution, artifacts = record_for(game, context)
    stage, = stages_for(repo, execution, Lifecycle.FAILED)
    assert stage.status == Lifecycle.FAILED and 'second click failed' in stage.outcome.detail
    report = repo.payload(artifacts['gameplay_execution_report'].id)
    assert report['completed'] == ({'kind': 'reveal', 'cell': (0, 1)},)
    assert report['failed'] == {'kind': 'reveal', 'cell': (0, 2)}
    assert set(artifacts) == {'gameplay_plan', 'gameplay_execution_report'}


@pytest.mark.parametrize('stage', ['batch', 'recognition', 'analysis'])
def test_cancel_during_worker_closes_history_and_ignores_late_result(app, game, monkeypatch, stage):
    from recognition_lab.app import gameplay_controller
    from recognition_lab.gameplay_execution import GameplayExecutor

    context = context_for(game)
    w = game.window
    controller = w.gameplay_controller
    entered, release = Event(), Event()
    owner, name = {
        'batch': (GameplayExecutor, 'execute'),
        'recognition': (w.pipeline, 'recognize_cells'),
        'analysis': (gameplay_controller, '_analyze_request'),
    }[stage]
    original = getattr(owner, name)

    def blocked(*args):
        entered.set()
        # Wake the GUI loop while the worker is still blocked at the gate.
        QCoreApplication.postEvent(w, QEvent(QEvent.Type.User))
        if not release.wait(5):
            raise RuntimeError('test did not release worker')
        return original(*args)

    monkeypatch.setattr(owner, name, blocked)
    (controller.start if stage == 'batch' else controller.start_refresh)()
    try:
        wait_until(entered.is_set, f'{stage} worker to reach its gate')
        assert entered.is_set()
        repo, execution, _ = record_for(game, context)
        iteration, = repo.store.children(execution.id)
        active = repo.store.children(iteration.id)[-1]
        assert execution.status == iteration.status == active.status == Lifecycle.RUNNING
        controller.cancel()
        cancelled = repo.store.get(execution.id)
        assert cancelled.status == (Lifecycle.RUNNING if stage == 'batch' else Lifecycle.CANCELLED)
    finally:
        release.set()

    wait_for_gameplay(w)
    wait_until(lambda: not w.operations.active, 'cancelled worker result to be delivered')
    assert not w.operations.active
    repo, execution, artifacts = record_for(game, context)
    assert execution.status == Lifecycle.CANCELLED
    operations = stages_for(repo, execution, Lifecycle.CANCELLED)
    assert operations[-1].status == Lifecycle.CANCELLED
    assert all(op.status == Lifecycle.COMPLETED for op in operations[:-1])
    assert 'solver_result' not in artifacts
    if stage == 'batch':
        assert repo.payload(artifacts['gameplay_execution_report'].id)['cancelled']
        assert not game.mouse.clicks
    else:
        assert execution == cancelled and operations[-1].occurrence is None
        assert w.history_panel.select_record(operations[-1].id)
        performance = w.performance_panel
        node, _, _ = performance._nodes[performance.selected_key]
        assert node.measurement == 'Operation lifecycle' and node.status == 'cancelled'
        assert dict(node.details)['Measured occurrence'] == 'Unavailable'
        assert w.history_timeline.span_records[w.diagnostics_panel.timeline.selected_identity] == node.key
        w.history_panel.return_to_live()


def test_gameplay_history_tree_preserves_order_inspection_and_summary(app, game):
    context = context_for(game)
    w = game.window
    w.gameplay_controller.start()
    wait_for_gameplay(w)
    repo, execution, artifacts = record_for(game, context)
    operations = stages_for(repo, execution, Lifecycle.COMPLETED)
    panel = w.history_panel
    panel.refresh()
    panel.filter.setCurrentText('Recognition')
    assert panel.items[execution.id].isHidden()
    panel.filter.setCurrentText('Gameplay')
    assert panel.select_record(execution.id)
    assert 'Play next step' in panel.summary.text() and 'Completed' in panel.summary.text()
    diagnostics = w.history_timeline
    performance = w.performance_panel
    root, = performance._roots
    assert root.duration_ms == execution.duration_ns / 1e6
    assert 'Scheduled waiting:' in dict(root.details)['Gameplay timing summary (recorded aggregates and total elapsed)']
    iteration = root.children[0]
    assert iteration.measurement == 'Iteration lifecycle'
    assert [node.key for node in iteration.children] == [operation.id for operation in operations]
    for operation in operations:
        source_identity = diagnostics.preferred[operation.id]
        node, _, _ = performance._nodes[performance.trace_key(source_identity)]
        assert node.duration_ms == operation.occurrence.occurrence.duration_ns / 1e6
        assert dict(node.details)['Operation lifecycle'] == f'{operation.duration_ns / 1e6:.3f} ms'
    assert (execution.id, 'before') in panel.items and (execution.id, 'after') in panel.items
    assert 'After' in w.content_label.text()
    assert w.solver_dashboard.fields['readiness'].text(1) == 'Historical · read-only'
    assert w.history_viewer.solver is not None
    properties = w.history_inspector.properties
    labels = {properties.topLevelItem(i).text(0) for i in range(properties.topLevelItemCount())}
    for kind, ref in artifacts.items():
        assert f'{kind} · {ref.id}' in labels

    assert panel.select_record(operations[1].id)
    assert w.content_label.text().startswith('Historical · Recaptured image')
    assert panel.select_record((execution.id, 'before'))
    before_result = w.history_viewer.presentation
    before_source = w.canvas.source_image
    panel.refresh()
    panel.order_button.click()
    assert panel.tree.currentItem() is panel.items[execution.id, 'before']
    panel.order_button.click()
    performance.select_trace_span(*diagnostics.preferred[operations[1].id])
    assert w.history_viewer.record.id == operations[1].id
    assert w.history_viewer.presentation is before_result and w.canvas.source_image is before_source
    assert panel.items[operations[1].id].parent().parent() is panel.items[execution.id]
    for ordered in (operations, tuple(reversed(operations))):
        assert panel.tree.topLevelItem(0) is panel.live_item
        assert panel.tree.currentItem() is panel.items[operations[1].id]
        iteration = panel.items[operations[1].iteration_id]
        assert iteration.isExpanded() and iteration.parent().isExpanded()
        assert [iteration.child(i) for i in range(iteration.childCount())] == [panel.items[op.id] for op in ordered]
        panel.order_button.click()
    panel.return_to_live()


@pytest.mark.parametrize("clear_history", [False, True], ids=["conflicting-source", "clear-history"])
def test_standalone_decision_and_consecutive_gameplay_bind_exact_inputs(app, game, monkeypatch, clear_history):
    from recognition_lab.history.gameplay_presentation import gameplay_views
    from recognition_lab.history.resolution import resolve_state
    from tests.integration.test_gameplay_workflow import board as gameplay_board
    from tests.support.cells import grids_result, recognition

    context = context_for(game)
    w = game.window
    repo = w.history_recorder.repository
    store = repo.store
    controller = w.gameplay_controller

    def drain_operation():
        wait_until(lambda: not w.operations.active, 'standalone operation to finish')

    monkeypatch.setattr(w.lifecycle_controller, 'update_loaded', lambda: None)
    first, second = gameplay_board(game.states), gameplay_board(game.states)
    source = grids_result(first, second)
    for grid in source.grids:
        candidate = grid.compact_result.candidate_geometry
        candidate.x_indices, candidate.y_indices = (0, 3), (0, 2)
    monkeypatch.setattr(w.pipeline, 'detect', lambda *args: source)
    monkeypatch.setattr(w.pipeline, 'geometry', lambda *args: source)
    monkeypatch.setattr(w.pipeline, 'recognize_cells', lambda image, result, grid: recognition(
        image, result, grid, gameplay_board(game.states) if result.carried_geometry else (first, second)[grid.detection_index]))
    w.recognition_controller.run('all')
    drain_operation()
    selection = w.session.selection
    owners = tuple(selection.snapshot.id_for_grid(grid) for grid in source.grids)
    selection.select(owners[1])
    w.solver_controller.run()
    selection.select(owners[0])
    drain_operation()
    assert w.solver_controller.current_result is None
    selection.select(owners[1])
    cells, solver = store.children(context.id)
    outputs = store.execution_output_artifacts(cells.id)
    original_cell = next(a for a in outputs if a.artifact_type == 'recognition_cells'
                         and repo.payload(a.id).detection_index == 1)
    detection = next(a for a in outputs if a.artifact_type == 'recognition_detection')
    geometry = next(a for a in outputs if a.artifact_type == 'recognition_geometry')
    original_result = next(a for a in store.output_artifacts(solver.id) if a.artifact_type == 'solver_result')
    original_board = next(a for a in store.input_artifacts(solver.id) if a.artifact_type == 'solver_input')
    original_image = store.initial_artifacts(context.id)[0]
    detection_source = repo.source(original_image.id)
    # Keep the fake game stationary so both accepted solver analyses can plan a step.
    monkeypatch.setattr(game.mouse, 'click', lambda **kwargs: game.mouse.clicks.append(kwargs))
    original_capture = controller._capture

    def capture():
        execution = store.children(context.id)[-1]
        assert sum(a.artifact_type == 'gameplay_execution_report'
                   for a in store.execution_output_artifacts(execution.id)) == 1
        return original_capture()

    monkeypatch.setattr(controller, '_capture', capture)
    previous_binding = set()
    for _ in range(2):
        decision = w.solver_controller.current_result
        controller.start()
        # A later replacement for the same grid cannot become the bound decision.
        assert controller.active
        w.solver_controller._results[decision.request.identity] = replace(
            decision, analysis=replace(decision.analysis, safe=((0, 2),)))
        wait_for_gameplay(w)
        assert w.session.result.detection_result is source.detection_result is repo.payload(detection.id)
        assert source.detection_result.source is detection_source
        assert w.session.result.detections[0] is source.detections[1]
        assert w.session.result.geometry_evidence is source.geometry_evidence is repo.payload(geometry.id)
        assert w.session.result.geometry_indices == (1,)
        execution = store.children(context.id)[-1]
        assert execution.status == Lifecycle.COMPLETED
        artifacts = {a.artifact_type: a for a in store.execution_output_artifacts(execution.id)}
        plan = repo.payload(artifacts['gameplay_plan'].id)
        assert plan['decision_inputs'] == {
            'observation': original_image.id, 'detection': detection.id, 'geometry': geometry.id,
            'recognition': original_cell.id, 'solver_input': original_board.id, 'solver_result': original_result.id,
        }
        before, after = execution.recognition_results
        assert before.role == 'before' and before.source_id == original_image.id
        assert set(before.artifact_ids) == {detection.id, geometry.id, original_cell.id,
                                            original_board.id, original_result.id} | previous_binding
        previous_binding = {artifacts['gameplay_recognition_binding'].id}
        assert after.role == 'after' and after.disposition == 'accepted'
        assert after.source_id == artifacts['gameplay_recapture'].id
        assert {detection.id, geometry.id, artifacts['recognition_cells'].id,
                artifacts['solver_result'].id} <= set(after.artifact_ids)
        assert plan['grid']['snapshot'] == str(decision.request.identity.snapshot)
        batch, recapture, cell_operation, analysis = stages_for(repo, execution, Lifecycle.COMPLETED)
        assert store.input_artifacts(batch.id) == (artifacts['gameplay_plan'],)
        assert store.predecessors(recapture.id) == (batch,)
        image = artifacts['gameplay_recapture']
        assert store.input_artifacts(cell_operation.id) == (image, detection, geometry)
        binding = repo.payload(artifacts['gameplay_recognition_binding'].id)
        assert binding['reused_grid']['snapshot'] == plan['grid']['snapshot']
        assert binding['geometry_carried'] and binding['grid']['detection_index'] == 0
        assert w.history_recorder.image_for_frame(w.session.frame) == image
        assert image.id != original_image.id
        np.testing.assert_array_equal(repo.payload(image.id), repo.payload(original_image.id))
        cell, board = store.input_artifacts(analysis.id)
        assert cell == artifacts['recognition_cells']
        before_cell, after_cell = repo.payload(original_cell.id), repo.payload(cell.id)
        assert after_cell is w.session.selection.cell_result.evidence
        assert before_cell is not after_cell
        assert after_cell.source is repo.source(image.id) is w.session.frame
        assert before_cell.source is repo.source(original_image.id)
        assert before_cell.board.cell_images is not after_cell.board.cell_images
        assert after_cell.geometry is source.geometry_evidence
        assert (after_cell.detection_index, after_cell.original_detection_index, after_cell.geometry_index) == (0, 1, 1)
        accepted = w.solver_controller.current_result
        assert repo.payload(board.id) is accepted.logical_board
        result = artifacts['solver_result']
        assert repo.payload(result.id) is accepted.evidence
        assert accepted.evidence.cell is after_cell
        plan_value, bound_analysis = repo.gameplay_decision(artifacts['gameplay_plan'].id)
        assert plan_value.reveal == tuple(action['cell'] for action in plan['actions'] if action['kind'] == 'reveal')
        assert plan_value.guess_probability == plan['guess_probability']
        assert bound_analysis is decision.evidence is repo.payload(original_result.id)
        assert bound_analysis.cell is before_cell
        assert bound_analysis.logical_board is not accepted.logical_board
        resolved = next(item for item in resolve_state(repo, analysis.id).artifacts if item.reference == result)
        assert resolved.observation_ids == (image.id,)
        viewer = w.history_viewer
        before_events = store.events(execution.id)
        assert (execution.id, 'before') in w.history_panel.items
        viewer.select((execution.id, 'before'))
        viewer.select(batch.id)
        assert viewer._image_key[0] == original_image.id
        assert viewer.solver is not None and viewer.solver.cell_artifact == original_cell.id
        assert viewer.solver.analysis.safe == decision.analysis.safe
        properties = w.history_inspector.properties
        batch_summary = next(properties.topLevelItem(i) for i in range(properties.topLevelItemCount())
                             if properties.topLevelItem(i).text(0) == 'Mouse batch')
        actions = next(batch_summary.child(i) for i in range(batch_summary.childCount())
                       if batch_summary.child(i).text(0) == 'Actions')
        assert actions.child(0).text(0).startswith('Action 0 · reveal')
        viewer.select(recapture.id)
        assert viewer._image_key[0] == original_image.id
        viewer.select((execution.id, 'after'))
        after = viewer.prepared
        viewer.select(cell_operation.id)
        assert viewer.prepared is after and after.reused_geometry and after.boards
        assert viewer.solver is not None and not after.numeric_results
        transform, prepared_image = w.canvas.transform, w.canvas.source_image
        w.canvas.clicked.emit(transform.to_viewport(8, 4))
        selected = viewer.selected_cell
        assert selected is not None
        viewer.select(analysis.id)
        assert viewer.selected_cell == selected
        assert w.canvas.source_image is prepared_image and w.canvas.transform == transform
        assert viewer.solver is not None and viewer.solver.cell_artifact == cell.id
        assert viewer.solver.analysis.probabilities == accepted.analysis.probabilities
        for owner in (execution, store.get(batch.iteration_id)):
            viewer.select(owner.id)
            assert viewer._image_key[0] == image.id and viewer.solver is not None
        viewer.select((execution.id, 'before'))
        assert viewer.solver is not None and viewer.solver.cell_artifact == original_cell.id
        assert viewer.selected_cell is None
        assert store.events(execution.id) == before_events
        viewer.return_to_live()
        original_payload = repo.payload

        def conflicting_binding(identity):
            value = original_payload(identity)
            if identity == artifacts['gameplay_recognition_binding'].id:
                return dict(value, reused_grid=dict(value['reused_grid'], detection_index=99))
            return value

        with monkeypatch.context() as patch:
            patch.setattr(repo, 'payload', conflicting_binding)
            viewer.select((execution.id, 'after'))
            assert not viewer.prepared.reused_geometry and not viewer.prepared.boards
            assert viewer.solver is None
        viewer.return_to_live()
        original_image, original_cell, original_board, original_result = image, cell, board, result
    assert len(game.mouse.clicks) == 2

    if not clear_history:
        pixels = w.session.frame.image.copy()
        pixels[0, 0, 0] ^= 255
        # Supply a different acquisition at the History boundary to exercise the
        # conflicting-evidence resolver without changing the eligible live decision.
        replacement = replace(w.session.frame, image=pixels)
        image_for_frame = w.history_recorder.image_for_frame
        with monkeypatch.context() as patch:
            patch.setattr(w.history_recorder, 'image_for_frame', lambda frame: image_for_frame(replacement))
            controller.start()
        controller.cancel()
        conflicting = store.children(context.id)[-1]
        plan_ref, *_ = store.output_artifacts(conflicting.id)
        decision_inputs = repo.payload(plan_ref.id)['decision_inputs']
        assert decision_inputs['observation'] is None
        assert decision_inputs['recognition'] == original_cell.id
        assert decision_inputs['solver_result'] == original_result.id
        view, = gameplay_views(repo, resolve_state(repo, conflicting.id))
        assert view.observation != original_image
        assert view.solver is None and view.cell is None
        assert 'physical game may have changed' in view.status
        assert len(game.mouse.clicks) == 2
        return

    # Rebuild History around the second recapture while retaining the original
    # inference acquisition as a separate observation.
    live_frame, carried = w.session.frame, w.session.result
    evidence = carried.detection_result
    assert carried.detection_indices == (1,)
    assert carried.detections[0] is evidence.detections[1]
    original_detections = evidence.detections
    live_cells = w.session.selection.cell_result.evidence
    removed = tuple(work.id for work in store.children(context.id))
    w.clear_history()
    assert w.session.selection.cell_result.evidence is live_cells
    w.solver_controller.run()
    drain_operation()
    resumed = w.history_recorder.current_context
    solver, = store.children(resumed.id)
    initial, *_ = store.initial_artifacts(resumed.id)
    link, = solver.recognition_results
    retained, = (ref for ref in store.input_artifacts(solver.id)
                 if ref.artifact_type == 'recognition_detection')
    assert retained.producer_id is None and retained.id in link.artifact_ids
    retained_cells, = (ref for ref in store.input_artifacts(solver.id)
                       if ref.artifact_type == 'recognition_cells')
    assert retained_cells.producer_id is None and retained_cells.id in link.artifact_ids
    assert repo.payload(retained_cells.id) is live_cells
    original_source = repo.detection_source(retained.id)
    assert original_source != initial.id == link.source_id
    assert repo.source(original_source) is evidence.source is detection_source
    assert repo.source(initial.id) is live_frame is w.session.frame
    assert repo.payload(retained.id) is w.session.result.detection_result is evidence
    assert evidence.detections is original_detections
    assert w.session.result.detection_indices == (1,)
    viewer.select(solver.id)
    assert viewer._image_key[0] == initial.id
    retained_geometry, = (ref for ref in store.input_artifacts(solver.id)
                          if ref.artifact_type == 'recognition_geometry')
    assert retained_geometry.producer_id is None
    assert repo.payload(retained_geometry.id) is source.geometry_evidence is carried.geometry_evidence
    assert viewer.prepared.reused_geometry
    assert viewer.prepared.detections == (evidence.detections[1],)
    shown, = viewer.prepared.grids
    assert shown.grid is source.grids[1] and shown.detection_index == 0
    for execution_id in removed:
        with pytest.raises(KeyError):
            store.get(execution_id)

    viewer.return_to_live()
    w.clear_history()
    monkeypatch.setattr(controller, '_capture', original_capture)
    controller.start()
    wait_for_gameplay(w)
    fresh = w.history_recorder.current_context
    gameplay, = store.children(fresh.id)
    before, after = gameplay.recognition_results
    reused = [store.get(key) for key in before.artifact_ids
              if store.get(key).artifact_type == 'recognition_cells']
    reused_cell, = reused
    assert reused_cell.producer_id is None and repo.payload(reused_cell.id) is live_cells
    assert repo.source(before.source_id) is live_frame
    assert repo.source(after.source_id) is w.session.frame
    assert w.session.selection.cell_result.evidence is not live_cells


def test_standalone_solver_history_timing_and_workload(app, game):
    from tests.support.operations import deliver

    context = context_for(game)
    window = game.window
    window.solver_controller.run()
    deliver(app, window.operations)
    repo, execution, artifacts = record_for(game, context)
    panel = window.history_panel
    window.show()
    window.inspection_tabs.setCurrentWidget(window.solver_panel)
    dashboard = window.solver_dashboard
    tree = dashboard.properties
    row = dashboard.fields['readiness']
    tree.setCurrentItem(row)
    tree.setFocus()
    app.processEvents()
    assert tree.hasFocus()
    assert row.text(1) != 'Historical · read-only'
    assert panel.select_record(execution.id)
    assert tree.hasFocus() and tree.selectedItems() == [row]
    assert dashboard.fields['readiness'] is row
    tree.actions()[0].trigger()
    assert app.clipboard().text() == row.toolTip(1) == row.text(1) == 'Historical · read-only'
    performance = window.performance_panel
    timeline = window.diagnostics_panel.timeline
    root, = performance._roots
    assert root.measurement == 'Execution lifecycle'
    assert dict(root.details)['Solver nodes'] == str(repo.payload(artifacts['solver_result'].id).analysis.nodes)
    lifecycle, worker = performance._traces
    assert timeline.selected_identity == (lifecycle.id, lifecycle.root.id)
    assert any(span.parent_id == worker.root.id for span in worker.spans)
    timeline.span_selected.emit(worker.id, worker.root.id)
    assert window.history_viewer.record.id == execution.id
    assert timeline.selected_identity == (worker.id, worker.root.id)
    assert window.inspector_pages.currentWidget() is performance.inspector
    panel.return_to_live()


def test_gameplay_uses_standalone_geometry_binding_after_failed_recapture_recognition(app, game, monkeypatch):
    from tests.support.operations import deliver

    context = context_for(game)
    w = game.window
    repo = w.history_recorder.repository
    store = repo.store
    controller = w.gameplay_controller
    monkeypatch.setattr(game.mouse, 'click', lambda **kwargs: game.mouse.clicks.append(kwargs))
    with monkeypatch.context() as patch:
        def fail(*args):
            raise RuntimeError('recognition failed on recapture')

        patch.setattr(w.pipeline, 'recognize_cells', fail)
        controller.start()
        wait_for_gameplay(w)

    failed, = store.children(context.id)
    assert failed.status == Lifecycle.FAILED
    assert w.session.result.carried_geometry
    w.recognition_controller.run_cells()
    deliver(app, w.operations)
    standalone = store.children(context.id)[-1]
    base_geometry, = [ref for ref in store.input_artifacts(standalone.id)
                      if ref.artifact_type == 'recognition_geometry']
    base = w.session.frame
    assert repo.source(repo.geometry_binding(base_geometry.id).display_id) is base

    w.solver_controller.run()
    deliver(app, w.operations)
    controller.start()
    wait_for_gameplay(w)
    resumed = store.children(context.id)[-1]
    assert resumed.status == Lifecycle.COMPLETED
    w.history_viewer.select((resumed.id, 'after'))
    assert w.history_viewer.prepared.reused_geometry
    assert w.history_viewer.prepared.boards == (w.session.selection.cell_result.board,)
    assert w.history_viewer.solver is not None


def test_exhausted_preview_execution_and_history(app, game):
    from minesweeper.solver.analysis import AnalysisStatus

    window = game.window
    context = context_for(game)
    result = window.solver_controller.current_result
    game.states[0][1] = game.states[1][1] = 'flag'
    game.initial.board.visible_predictions = board(game.states).visible_predictions
    analysis = replace(result.analysis, status=AnalysisStatus.BUDGET_EXHAUSTED,
                       safe=((0, 0), (0, 1)), mines=((0, 2),), unresolved=((1, 1), (1, 2)))
    window.solver_controller._results[result.request.identity] = replace(result, analysis=analysis)
    window.refresh_selection()
    assert window.solver_dashboard.auto_flag.isChecked()
    fields = window.solver_dashboard.fields
    assert fields['next_step'].text(1) == '1 unflag · 0 flag · 2 reveal'
    assert fields['readiness'].text(1) == 'Ready' and fields['guess'].text(1) == '—'

    def click(**kwargs):
        game.mouse.clicks.append((kwargs['button'], game.mouse.target))
        column = int((game.mouse.target[0] - 2) // 4)
        game.states[0][column] = 'hidden' if kwargs['button'] == 'right' else 'revealed_empty'

    game.mouse.click = click
    window.gameplay_controller.start()
    wait_for_gameplay(window)
    assert game.mouse.clicks == [('right', (8, 4)), ('left', (4, 4)), ('left', (8, 4))]
    assert game.states == [['revealed_empty', 'revealed_empty', 'hidden'], ['one', 'flag', 'hidden']]
    assert len(game.capture) == 1 and not game.warnings
    repo, _, artifacts = record_for(game, context)
    actions = ({'kind': 'unflag', 'cell': (0, 1)}, {'kind': 'reveal', 'cell': (0, 0)},
               {'kind': 'reveal', 'cell': (0, 1)})
    window.solver_dashboard.auto_flag.setChecked(False)
    plan = repo.payload(artifacts['gameplay_plan'].id)
    assert plan['actions'] == actions and plan['guess_probability'] is None
    assert repo.payload(artifacts['gameplay_execution_report'].id)['completed'] == actions
