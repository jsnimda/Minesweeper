"""Live execution retention through normal GUI-thread result publication."""
from concurrent.futures import CancelledError
from dataclasses import replace
from types import SimpleNamespace

from PIL import Image

from recognition_lab.app import main_window as ui
from recognition_lab.execution import Lifecycle
from recognition_lab.recognition.pipeline import CellGridError
from recognition_lab.recognition.trace import trace_scope, traced_job
from tests.integration.test_capture_continuation import window
from tests.integration.test_recognition_history import prepare
from tests.support.cells import board, grids_result, recognition
from tests.support.operations import deliver


def roots(window):
    tree = window.performance_panel.tree
    return tuple(tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount()))


def run(app, window, mode):
    window.recognition_controller.run(mode)
    deliver(app, window.operations)


def traced_fixture(window, monkeypatch):
    predictions = board(), board(offset=12)
    geometry = grids_result(*predictions)
    detected = replace(geometry, grids=[], geometry_provenance=None)
    pipeline = window.pipeline
    pipeline.phase, pipeline.phase_id = object(), 2
    pipeline.cell, pipeline.cell_id = SimpleNamespace(spec=SimpleNamespace(architecture='fixture')), 3
    pipeline.numeric = pipeline.numeric_id = None

    @traced_job('Detection API', lambda value, trace: replace(value, execution_trace=trace, detection_trace=trace))
    def detect(image, settings):
        return replace(detected, detections=[replace(d) for d in detected.detections], timings={})

    @traced_job('Geometry API', lambda value, trace: replace(value, execution_trace=trace))
    def locate(image, result, settings):
        return replace(geometry, detections=result.detections, detection_provenance=result.detection_provenance,
                       grids=[replace(g) for g in geometry.grids], timings={})

    @traced_job('Cell recognition API', lambda value, trace: replace(value, execution_trace=trace))
    def cells(image, result, grid):
        with trace_scope('Forward'):
            return recognition(image, result, grid, predictions[grid.detection_index])

    monkeypatch.setattr(pipeline, 'detect', detect)
    monkeypatch.setattr(pipeline, 'geometry', locate)
    monkeypatch.setattr(pipeline, 'recognize_cells', cells)
    return cells


def test_replacements_keep_complete_runs_and_history(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    traced_fixture(window, monkeypatch)
    store = recorder.repository.store
    run(app, window, 'all')
    state = window.session.selection
    execution, = store.children(context.id)
    original_trace, = window.performance_panel._traces
    first, second = (value for _, value in state.cell_results())
    live = window.live_performance
    ref = live.operation_for(second)
    assert ref.execution_id == execution.id and ref != live.operation_for(first)
    assert original_trace.spans[ref.span_id].name == 'Grid (detection 2)'
    assert roots(window) == ('#1 Run All',)

    state.select(state.snapshot.geometry_id(1))
    for number in (2, 3):
        window.recognition_controller.run_cells()
        deliver(app, window.operations)
        assert roots(window) == ('#1 Run All', f'#{number} Cell recognition')
        assert live.operation_for(second) is None and live.operation_for(first).execution_id == execution.id
        assert window.performance_panel._traces[0] == original_trace
        root = window.performance_panel._roots[0]
        def span_ids(node):
            return [node.span_id, *(span for child in node.children for span in span_ids(child))]
        assert set(span_ids(root)) == {span.id for span in original_trace.spans}

    run(app, window, 'geometry')
    assert roots(window) == ('#1 Run All', '#4 Geometry')
    assert live.operation_for(state.detection_identity).execution_id == execution.id
    assert live.operation_for(state.geometry_identity).execution_id == store.children(context.id)[3].id

    run(app, window, 'all')
    assert roots(window) == ('#5 Run All',)
    run(app, window, 'yolo')
    assert roots(window) == ('#6 Detection',)
    history = store.children(context.id)
    assert len(history) == 6 and all(item.status == Lifecycle.COMPLETED for item in history)
    trace_ref, = [ref for ref in store.output_artifacts(execution.id) if ref.artifact_type == 'recognition_trace']
    assert recorder.repository.payload(trace_ref.id) == original_trace

    path = tmp_path / 'next.png'
    Image.new('RGB', (32, 20)).save(path)
    window.load_image(path)
    assert roots(window) == () and window.performance_panel._traces == ()
    run(app, window, 'yolo')
    assert roots(window) == ('#7 Detection',)
    assert store.children(context.id) == history


def test_partial_failed_and_cancelled_attempts(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    original_cells = traced_fixture(window, monkeypatch)
    original_detect = window.pipeline.detect
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: None)

    def cells(image, result, grid):
        if grid.detection_index == 1:
            raise CellGridError('failed cell')
        return original_cells(image, result, grid)

    monkeypatch.setattr(window.pipeline, 'recognize_cells', cells)
    run(app, window, 'all')
    assert roots(window) == ('#1 Run All [partial]',)
    assert len(window.session.selection.cell_results()) == 1
    assert any(span.status == 'failed' for span in window.performance_panel._traces[0].spans)

    for number, error, status in ((2, RuntimeError, 'failed'), (3, CancelledError, 'cancelled')):
        @traced_job('Detection API', lambda value, trace: value)
        def detect(*args):
            with trace_scope('Detector operation'):
                raise error('fixture')
        monkeypatch.setattr(window.pipeline, 'detect', detect)
        run(app, window, 'yolo')
        assert roots(window) == ('#1 Run All [partial]', f'#{number} Detection [{status}]')
        assert [span.name for span in window.performance_panel._traces[-1].spans] == [
            'Detection API', 'Detector operation']

    monkeypatch.setattr(window.pipeline, 'detect', original_detect)
    run(app, window, 'yolo')
    assert roots(window) == ('#4 Detection',)
    store = recorder.repository.store
    executions = store.children(context.id)
    assert [item.status for item in executions] == [
        Lifecycle.COMPLETED, Lifecycle.FAILED, Lifecycle.CANCELLED, Lifecycle.COMPLETED]
    for execution in executions[1:3]:
        trace_ref, = [ref for ref in store.output_artifacts(execution.id) if ref.artifact_type == 'recognition_trace']
        assert len(recorder.repository.payload(trace_ref.id).spans) == 2


def test_numeric_replacement_preserves_other_producers_and_run_all_history(app, window, tmp_path, monkeypatch):
    from recognition_lab.recognition.results import Detection
    from tests.recognition.test_numeric_pipeline import Model

    recorder, context = prepare(window, tmp_path)
    traced_fixture(window, monkeypatch)
    pipeline = window.pipeline
    pipeline.numeric = SimpleNamespace(model=Model(), metadata={})
    pipeline.numeric_id, pipeline.numeric_path = 4, 'numeric.pt'
    pipeline.numeric_identity = SimpleNamespace(sha256='fixture', fingerprint_status='available')
    original_detect = pipeline.detect

    def detect(*args):
        detected = original_detect(*args)
        return replace(detected, detections=[*detected.detections,
            Detection('mine_counter', .9, (1, 12, 7, 16)),
            Detection('mine_counter', .9, (18, 12, 24, 16))])

    monkeypatch.setattr(pipeline, 'detect', detect)
    run(app, window, 'all')
    state, live = window.session.selection, window.live_performance
    repo = recorder.repository
    store = repo.store
    original_record, = store.children(context.id)
    original_operations = store.children(original_record.id)
    original_artifacts = store.execution_output_artifacts(original_record.id)
    original_root, = window.performance_panel._roots
    original_trace, = window.performance_panel._traces
    original_values = dict(state.numeric_results)
    assert [value.detection.name for value in original_values.values()] == ['timer', 'mine_counter', 'mine_counter']
    selected_index = 3

    def current(index):
        return state.current_numeric_result(index, window.session.frame.image, pipeline)

    def resolve(reference, trace):
        span, = [span for span in trace.spans if span.id == reference.span_id]
        assert (trace.id, span.id) in window.performance_panel._trace_keys
        return span

    original_refs = {index: live.operation_for(value) for index, value in original_values.items()}
    assert len(set(original_refs.values())) == len(original_values)
    for index, value in original_values.items():
        ref = original_refs[index]
        assert ref.execution_id == original_record.id
        producer = resolve(ref, original_trace)
        assert producer.name == f'{value.detection.name} (detection {index + 1})'
        assert original_trace.spans[producer.parent_id].name == 'Numeric recognition stage'
        assert any(span.parent_id == producer.id and span.name == 'Numeric recognition API'
                   for span in original_trace.spans)

    state.select(state.snapshot.detection_id(selected_index))
    previous = original_values[selected_index]
    for number in (2, 3):
        window.recognition_controller.run_numeric()
        deliver(app, window.operations)
        assert roots(window) == ('#1 Run All', f'#{number} Numeric recognition')
        value = current(selected_index)
        assert value is not None and value is not previous
        assert live.operation_for(previous) is None
        ref = live.operation_for(value)
        assert ref.execution_id == store.children(context.id)[number - 1].id
        trace = value.execution_trace
        assert resolve(ref, trace) == trace.root
        assert trace.root.name == 'Numeric recognition API'
        assert any(span.parent_id == ref.span_id and span.name == 'Numeric crop extraction'
                   for span in trace.spans)
        for index in original_values.keys() - {selected_index}:
            assert current(index) is original_values[index]
            assert live.operation_for(current(index)) == original_refs[index]
            resolve(original_refs[index], original_trace)
        assert window.performance_panel._roots[0] == original_root
        assert window.performance_panel._traces == (original_trace, trace)
        previous = value

    run(app, window, 'all')
    assert roots(window) == ('#4 Run All',)
    assert live.operation_for(previous) is None
    assert all(live.operation_for(value) is None for value in original_values.values())
    assert len(store.children(context.id)) == 4
    assert store.get(original_record.id) == original_record
    assert store.children(original_record.id) == original_operations
    assert store.execution_output_artifacts(original_record.id) == original_artifacts
    trace_ref, = [ref for ref in original_artifacts if ref.artifact_type == 'recognition_trace']
    assert repo.payload(trace_ref.id) == original_trace
