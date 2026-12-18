import numpy as np

from recognition_lab.execution import Lifecycle
from tests.integration.test_gameplay_workflow import game, drain
from tests.integration.test_capture_continuation import window


def context_for(game):
    recorder = game.window.history_recorder
    return recorder.record_capture(game.window.session.frame, region=False)


def record_for(game, context):
    repo = game.window.history_recorder.repository
    execution, = repo.store.children(context.id)
    artifacts = {item.artifact_type: item for item in repo.store.output_artifacts(execution.id)}
    return repo, execution, artifacts


def test_single_step_records_plan_report_and_results(app, game):
    context = context_for(game)
    original = game.window.session.frame.image.copy()
    game.window.gameplay_controller.start()
    drain(app, game.window)
    repo, execution, artifacts = record_for(game, context)
    assert execution.status == Lifecycle.COMPLETED and execution.duration_ns is not None
    assert execution.configuration.values['workflow'] == 'single_step'
    assert execution.configuration.values['capture']['backend'] == 'MSS'
    assert execution.configuration.values['solver']['mode']
    assert execution.configuration.values['recognition']['cell']
    assert np.array_equal(repo.payload(repo.store.input_artifacts(execution.id)[0].id), original)
    assert repo.payload(artifacts['gameplay_plan'].id)['actions'] == ({'kind': 'reveal', 'cell': (0, 1)},)
    report = repo.payload(artifacts['gameplay_execution_report'].id)
    assert report['completed'] == ({'kind': 'reveal', 'cell': (0, 1)},) and report['finished']
    assert {'gameplay_recapture', 'recognition_cells', 'solver_result'} <= artifacts.keys()
    assert np.array_equal(repo.payload(artifacts['gameplay_recapture'].id), game.pixels)
    assert game.window.history_recorder.current_context.id == context.id
    assert len(repo.store.children(repo.session.id)) == 1


def test_recapture_analyze_has_no_actions(app, game):
    context = context_for(game)
    game.window.gameplay_controller.start_refresh()
    drain(app, game.window)
    repo, execution, artifacts = record_for(game, context)
    assert execution.status == Lifecycle.COMPLETED
    assert execution.configuration.values['workflow'] == 'recapture_analyze'
    assert {'gameplay_recapture', 'recognition_cells', 'solver_result'} <= artifacts.keys()
    assert 'gameplay_plan' not in artifacts and 'gameplay_execution_report' not in artifacts
    assert not game.mouse.clicks and game.window.history_recorder.current_context.id == context.id


def test_partial_failure_keeps_report_and_recapture(app, game, monkeypatch):
    context = context_for(game)
    def fail(*args):
        raise RuntimeError('recognition failed')
    monkeypatch.setattr(game.window.pipeline, 'recognize_cells', fail)
    game.window.gameplay_controller.start()
    drain(app, game.window)
    repo, execution, artifacts = record_for(game, context)
    assert execution.status == Lifecycle.FAILED and 'recognition failed' in execution.outcome.detail
    assert {'gameplay_plan', 'gameplay_execution_report', 'gameplay_recapture'} <= artifacts.keys()
    assert len(repo.payload(artifacts['gameplay_execution_report'].id)['completed']) == 1
    assert 'recognition_cells' not in artifacts


def test_recording_failure_does_not_disrupt_workflow(app, game, monkeypatch):
    context = context_for(game)
    repo = game.window.history_recorder.repository
    original = repo.record_result_payload
    def fail(context_id, kind, payload, **kwargs):
        if kind == 'gameplay_plan':
            raise ValueError('recording failed')
        return original(context_id, kind, payload, **kwargs)
    monkeypatch.setattr(repo, 'record_result_payload', fail)
    game.window.gameplay_controller.start()
    drain(app, game.window)
    _, execution, artifacts = record_for(game, context)
    assert execution.status == Lifecycle.COMPLETED
    assert len(game.mouse.clicks) == 1 and game.window.solver_controller.current_result is not None
    assert 'gameplay_execution_report' in artifacts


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


def test_no_context_does_not_block_refresh(app, game):
    recorder = game.window.history_recorder
    assert recorder.current_context is None
    game.window.gameplay_controller.start_refresh()
    drain(app, game.window)
    assert game.window.solver_controller.current_result is not None
    assert recorder.repository.store.children(recorder.repository.session.id) == ()
