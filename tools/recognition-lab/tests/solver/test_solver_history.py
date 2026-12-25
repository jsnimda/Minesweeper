import gc
import weakref
from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from recognition_lab.execution import Lifecycle
from recognition_lab.history.recording import HistoryRecorder
from recognition_lab.history.solver import SolverExecutionRecorder
from recognition_lab.solver_controller import SolverSettings
from tests.solver.test_solver_controller import setup, complete, counter


def attach(state):
    recorder = HistoryRecorder()
    recorder.record_acquisition(state.session.frame, source_type='test', source_description='test')
    state.controller.history = SolverExecutionRecorder(recorder, lambda *args: None)
    return recorder


def execution(recorder):
    return recorder.repository.store.children(recorder.current_context.id)[0]


def test_solver_history_shares_original_evidence(setup):
    recorder = attach(setup)
    setup.settings[0] = SolverSettings(mode='probability', node_budget=100)
    setup.controller.run()
    result = complete(setup)
    repo = recorder.repository
    record = execution(recorder)
    assert record.status == Lifecycle.COMPLETED and record.duration_ns is not None
    assert record.configuration.values['mode'] == 'probability'
    board = repo.payload(next(item.id for item in repo.store.input_artifacts(record.id)
                              if item.artifact_type == 'solver_input'))
    snapshot = repo.payload(repo.store.output_artifacts(record.id)[0].id)
    assert board is result.logical_board
    assert board.cells[0][0] == 1
    trace, = [artifact for artifact in repo.store.output_artifacts(record.id)
              if artifact.artifact_type == 'solver_trace']
    assert repo.payload(trace.id) == result.execution_trace
    assert snapshot is result.evidence
    assert snapshot.analysis is result.analysis
    assert snapshot.analysis.partition is result.analysis.partition
    assert snapshot.analysis.counting[0].constraints is snapshot.analysis.partition[0].constraints
    assert snapshot.logical_board is board
    assert snapshot.settings is result.request.settings
    assert snapshot.cell is setup.values[0].evidence
    assert all(value is None or isinstance(value, Fraction) for _, value in snapshot.analysis.probabilities)
    assert not setup.values[0].board.visible_predictions.flags.writeable
    with pytest.raises(FrozenInstanceError):
        board.cells = ()
    with pytest.raises(FrozenInstanceError):
        snapshot.analysis.probabilities = ()

    setup.controller.run()
    second = complete(setup)
    assert second.analysis == snapshot.analysis
    assert second.analysis is not snapshot.analysis
    assert second.analysis.partition is not snapshot.analysis.partition
    assert repo.payload(repo.store.output_artifacts(record.id)[0].id) is snapshot
    assert second.evidence is not snapshot
    assert second.evidence.cell is snapshot.cell
    counts = snapshot.analysis.counting[0].counts
    assert counts == second.analysis.counting[0].counts
    assert counts is not second.analysis.counting[0].counts
    with pytest.raises(FrozenInstanceError):
        counts.by_mines = ()
    retained = weakref.ref(counts)
    del counts, snapshot, result
    gc.collect()
    assert retained() is not None
    recorder.clear()
    gc.collect()
    assert retained() is None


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
    monkeypatch.setattr(recorder.repository, 'record_solver', lambda *a, **k: (_ for _ in ()).throw(ValueError('broken')))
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
    assert [item.artifact_type for item in store.input_artifacts(record.id)] == ['image', 'solver_input']
    assert not store.output_artifacts(record.id)


@pytest.mark.parametrize(('settings', 'status'), [
    (SolverSettings(mode='deduction'), 'contradictory'),
    (SolverSettings(mode='probability', node_budget=0), 'budget_exhausted'),
])
def test_history_retains_unsuccessful_analysis_and_diagnostics(setup, settings, status):
    recorder = attach(setup)
    if status == "contradictory":
        counter(setup, "0")
    setup.settings[0] = settings
    setup.controller.run()
    value = complete(setup)
    repo = recorder.repository
    artifact, = (item for item in repo.store.output_artifacts(execution(recorder).id)
                 if item.artifact_type == 'solver_result')
    evidence = repo.payload(artifact.id)
    assert evidence.analysis is value.analysis
    assert evidence.analysis.status == status
    assert evidence.settings is settings
    assert evidence.logical_board.total_mines == (0 if status == "contradictory" else None)
    if status == 'contradictory':
        assert evidence.analysis.contradictions
        assert evidence.analysis.probabilities is None
    else:
        assert evidence.analysis.counting
        assert any(probability is None for _, probability in evidence.analysis.probabilities)


def test_obsolete_delivery_keeps_request_board_without_publishing_analysis(setup):
    recorder = attach(setup)
    setup.controller.run()
    worker, done, _ = setup.pending.pop()
    original = worker()
    setup.settings[0] = SolverSettings(use_global_mine_count=False)
    setup.controller.settings_changed()
    done(original)
    repo = recorder.repository
    record = execution(recorder)
    assert record.status == Lifecycle.COMPLETED
    link, = record.recognition_results
    assert link.disposition == 'obsolete'
    logical, = (item for item in repo.store.input_artifacts(record.id) if item.artifact_type == 'solver_input')
    assert repo.payload(logical.id) is original.evidence.logical_board
    assert all(item.artifact_type != 'solver_result' for item in repo.store.output_artifacts(record.id))
    assert setup.controller.current_result is None
