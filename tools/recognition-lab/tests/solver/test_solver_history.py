from fractions import Fraction

from recognition_lab.execution import Lifecycle
from recognition_lab.history.recording import HistoryRecorder
from recognition_lab.history.solver import SolverExecutionRecorder
from recognition_lab.solver_controller import SolverSettings
from tests.solver.test_solver_controller import setup, complete


def attach(state):
    recorder = HistoryRecorder()
    recorder.record_acquisition(state.session.frame, source_type='test', source_description='test')
    state.controller.history = SolverExecutionRecorder(recorder, lambda *args: None)
    return recorder


def execution(recorder):
    return recorder.repository.store.children(recorder.current_context.id)[0]


def test_solver_history_snapshots(setup):
    recorder = attach(setup)
    setup.settings[0] = SolverSettings(mode='probability', node_budget=100)
    setup.controller.run()
    result = complete(setup)
    repo = recorder.repository
    record = execution(recorder)
    assert record.status == Lifecycle.COMPLETED and record.duration_ns is not None
    assert record.configuration.values['mode'] == 'probability'
    board = repo.payload(repo.store.input_artifacts(record.id)[0].id)
    snapshot = repo.payload(repo.store.output_artifacts(record.id)[0].id)
    assert board['cells'][0][0] == 1
    trace, = [artifact for artifact in repo.store.output_artifacts(record.id)
              if artifact.artifact_type == 'solver_trace']
    assert repo.payload(trace.id) == result.execution_trace
    assert snapshot['analysis']['safe'] == result.analysis.safe
    assert snapshot['analysis']['status'] == result.analysis.status
    for (cell, probability), (_, saved) in zip(result.analysis.probabilities, snapshot['analysis']['probabilities']):
        assert saved is None if probability is None else Fraction(saved['numerator'], saved['denominator']) == probability
    assert not setup.values[0].board.visible_predictions.flags.writeable
    board['cells'] = ()
    assert repo.payload(repo.store.input_artifacts(record.id)[0].id)['cells'][0][0] == 1


def test_solver_failure_records_outcome(setup, monkeypatch):
    recorder = attach(setup)
    import recognition_lab.solver_controller as module
    monkeypatch.setattr(module, 'analyze_board', lambda *args, **kwargs: (_ for _ in ()).throw(ValueError('bad board')))
    setup.controller.run()
    worker, _, _ = setup.pending.pop()
    try:
        worker()
    except ValueError as exc:
        from recognition_lab.app.operations import Operation
        setup.controller.handle_failure(Operation(7, 'solver analysis', True, lambda _: None), str(exc), 'details')
    record = execution(recorder)
    assert record.status == Lifecycle.FAILED and record.outcome.detail == 'bad board'
    assert recorder.repository.store.input_artifacts(record.id)


def test_recording_failure_does_not_block_solver(setup, monkeypatch):
    recorder = attach(setup)
    monkeypatch.setattr(recorder.repository, 'record_result_payload', lambda *a, **k: (_ for _ in ()).throw(ValueError('broken')))
    setup.controller.run()
    result = complete(setup)
    assert setup.controller.current_result is result
    assert execution(recorder).status == Lifecycle.COMPLETED


def test_missing_context_and_recorder_exception_do_not_block_solver(setup, monkeypatch):
    recorder = HistoryRecorder()
    history = SolverExecutionRecorder(recorder, lambda *args: None)
    setup.controller.history = history
    setup.controller.run()
    result = complete(setup)
    assert setup.controller.current_result is result
    assert recorder.repository.store.children(recorder.repository.session.id) == ()
    monkeypatch.setattr(history, 'started', lambda *args: (_ for _ in ()).throw(ValueError('broken')))
    setup.controller.run()
    result = complete(setup)
    assert setup.controller.current_result is result


def test_cancelled_solver_attempt_keeps_input_and_has_no_result(setup):
    from recognition_lab.app.operations import Operation

    recorder = attach(setup)
    setup.controller.run()
    worker, _, _ = setup.pending.pop()
    worker()
    setup.controller.handle_failure(Operation(7, 'solver analysis', True, lambda _: None),
                                    'cancelled', 'details', cancelled=True)
    record = execution(recorder)
    store = recorder.repository.store
    assert record.status == Lifecycle.CANCELLED and record.outcome.code == 'worker_cancelled'
    assert [item.artifact_type for item in store.input_artifacts(record.id)] == ['solver_input']
    assert not store.output_artifacts(record.id)
