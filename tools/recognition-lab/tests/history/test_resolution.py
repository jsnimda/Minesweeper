import numpy as np
import pytest

from recognition_lab.execution import Lifecycle
from recognition_lab.history.repository import HistoryRepository
from recognition_lab.history.resolution import resolve_state


@pytest.fixture
def history():
    repo = HistoryRepository()
    pixels = np.zeros((4, 4, 3), dtype=np.uint8)
    context = repo.record_acquisition(source_type='image file', source_description='board',
                                      image=pixels, metadata={})
    image, _ = repo.store.initial_artifacts(context.id)
    return repo, context, image, pixels


def artifacts(repo, record):
    return {item.reference.id: item for item in resolve_state(repo, record.id).artifacts}


def result(repo, context, producer, kind):
    return repo.record_result_payload(context.id, kind, {}, producer_id=producer.id)


@pytest.mark.parametrize('source', ['image file', 'screen capture', 'region capture'])
def test_acquisition_event_and_operations(history, source):
    repo, _, _, pixels = history
    store = repo.store
    context = repo.record_acquisition(source_type=source, source_description=source,
                                      image=pixels, metadata={})
    image, _ = store.initial_artifacts(context.id)
    execution = store.create_execution(context.id, source)
    operation = store.create_operation(execution.id, 'Acquire', category='acquisition')
    assert not resolve_state(repo, operation.id).observations
    store.record_event(execution.id, 'image_acquired', artifact_ids=(image.id,))
    for work in (context, execution, operation):
        observation, = resolve_state(repo, work.id).observations
        assert observation.reference == image and observation.available


def test_run_all_and_reused_inputs(history, monkeypatch):
    repo, context, image, _ = history
    store = repo.store
    run = store.create_execution(context.id, 'all recognition')
    detection = store.create_operation(run.id, 'Detection')
    geometry = store.create_operation(run.id, 'Geometry')
    cells = [store.create_operation(run.id, f'Grid {i}') for i in range(2)]
    numbers = [store.create_operation(run.id, f'Number {i}') for i in range(2)]
    for work in (run, detection, geometry, *cells, *numbers):
        store.add_input(work.id, image.id)
    detected = result(repo, context, detection, 'recognition_detection')
    grid = result(repo, context, geometry, 'recognition_geometry')
    store.add_input(geometry.id, detected.id)
    for work in cells:
        store.add_input(work.id, grid.id)
        store.add_dependency(geometry.id, work.id)
    cell_refs = [result(repo, context, work, 'recognition_cells') for work in cells]
    numeric_refs = [result(repo, context, work, 'recognition_numeric') for work in numbers]
    fallback = result(repo, context, run, 'recognition_numeric_aggregate')

    def fail(*args):
        pytest.fail('Resolving metadata read a payload')

    monkeypatch.setattr(repo, 'payload', fail)
    assert set(artifacts(repo, detection)) == {image.id, detected.id}
    assert set(artifacts(repo, geometry)) == {image.id, grid.id, detected.id}
    assert set(artifacts(repo, cells[0])) == {image.id, grid.id, detected.id, cell_refs[0].id}
    state = resolve_state(repo, run.id)
    assert [item.reference for item in state.results_for(image.id)] == [
        detected, grid, *cell_refs, *numeric_refs, fallback]
    assert resolve_state(repo, run.id) == state

    standalone = store.create_execution(context.id, 'cell recognition')
    operation = store.create_operation(standalone.id, 'Cell recognition API')
    for ref in (image, detected, grid):
        store.add_input(operation.id, ref.id)
    repeated = result(repo, context, operation, 'recognition_cells')
    assert set(artifacts(repo, standalone)) == {image.id, detected.id, grid.id, repeated.id}
    assert artifacts(repo, operation)[repeated.id].observation_ids == (image.id,)


def test_distinct_equal_observations_and_ambiguous_results(history):
    repo, context, image, pixels = history
    store = repo.store
    other = repo.record_image_observation(context.id, pixels)
    run = store.create_execution(context.id, 'all recognition')
    for ref in (image, other):
        store.add_input(run.id, ref.id)
        op = store.create_operation(run.id, 'Detection')
        store.add_input(op.id, ref.id)
        result(repo, context, op, 'recognition_detection')
    fallback = result(repo, context, run, 'recognition_detection')
    state = resolve_state(repo, run.id)
    assert [item.reference for item in state.observations] == [image, other]
    assert all(len(state.results_for(ref.id)) == 1 for ref in (image, other))
    assert artifacts(repo, run)[fallback.id].observation_status == 'ambiguous'


def test_partial_iteration_fallback_and_cycles(history):
    repo, context, image, _ = history
    store = repo.store
    run = store.create_execution(context.id, 'all recognition')
    iteration = store.create_iteration(run.id, 'recorded iteration')
    failed = store.create_operation(iteration.id, 'failed')
    skipped = store.create_operation(iteration.id, 'skipped')
    cancelled = store.create_operation(run.id, 'cancelled')
    store.transition(run.id, Lifecycle.RUNNING)
    store.transition(iteration.id, Lifecycle.RUNNING)
    store.transition(failed.id, Lifecycle.RUNNING)
    store.transition(failed.id, Lifecycle.FAILED)
    store.transition(skipped.id, Lifecycle.SKIPPED)
    store.transition(cancelled.id, Lifecycle.CANCELLED)
    partial = result(repo, context, failed, 'recognition_detection')
    store.add_input(failed.id, image.id)
    store.add_input(failed.id, partial.id)
    fallback = result(repo, context, run, 'recognition_geometry')
    assert set(artifacts(repo, iteration)) == {image.id, partial.id}
    assert not artifacts(repo, skipped) and not artifacts(repo, cancelled)
    assert artifacts(repo, run)[fallback.id].observation_status == 'unavailable'


def test_solver_and_gameplay_ownership(history):
    repo, context, image, pixels = history
    store = repo.store
    solver = store.create_execution(context.id, 'solver analysis')
    board = store.create_artifact(context.id, 'solver_input')
    store.add_input(solver.id, board.id)
    analysis = result(repo, context, solver, 'solver_result')
    resolved = artifacts(repo, solver)
    assert set(resolved) == {board.id, analysis.id}
    assert resolved[analysis.id].supporting_ids == (board.id,)
    assert not resolved[board.id].available

    game = store.create_execution(context.id, 'gameplay')
    store.add_input(game.id, image.id)
    recapture = store.create_artifact(context.id, 'gameplay_recapture', producer_id=game.id)
    repo.register_image(recapture.id, pixels)
    plan = result(repo, context, game, 'gameplay_plan')
    post = result(repo, context, game, 'recognition_cells')
    post_solver = result(repo, context, game, 'solver_result')
    state = resolve_state(repo, game.id)
    assert [item.reference for item in state.observations] == [image, recapture]
    assert [item.reference for item in state.results_for(image.id)] == [plan]
    assert not state.results_for(recapture.id)
    assert all(artifacts(repo, game)[ref.id].observation_status == 'unavailable'
               for ref in (post, post_solver))
    repo.clear()
    assert resolve_state(repo, game.id) is None
    assert resolve_state(repo, 'missing') is None
