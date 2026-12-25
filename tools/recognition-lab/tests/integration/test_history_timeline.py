def test_recorded_projection_preserves_nested_overlap_and_source_identity(app):
    from recognition_lab.execution import ExecutionStore, Lifecycle, OccurrenceTiming
    from recognition_lab.inspection.history_timeline import _presentation

    ticks = iter(range(0, 1_000_000, 1000))
    store = ExecutionStore(monotonic_clock=lambda: next(ticks))
    session = store.create_session()
    context = store.create_input_context(session.id, source_type='fixture', source_description='fixture')
    execution = store.create_execution(context.id, 'Recognition')
    store.transition(execution.id, Lifecycle.RUNNING)
    parent = store.create_operation(execution.id, 'Parent')
    store.transition(parent.id, Lifecycle.RUNNING)
    child = store.create_operation(execution.id, 'Child', parent_operation_id=parent.id)
    sibling = store.create_operation(execution.id, 'Overlapping sibling')
    independent = store.create_operation(execution.id, 'Different clock')
    for operation, domain, span_id, parent_id, end in (
        (child, 'worker', 2, 1, 300),
        (sibling, 'worker', 3, None, 500),
        (independent, 'other', 1, None, 400),
        (parent, 'worker', 1, None, 400),
    ):
        if operation is not parent:
            store.transition(operation.id, Lifecycle.RUNNING)
        store.record_operation_occurrence(
            operation.id, OccurrenceTiming(domain, 100, end, 'trace', span_id, parent_id))
        store.transition(operation.id, Lifecycle.COMPLETED)
    store.transition(execution.id, Lifecycle.FAILED)

    records = (store.get(execution.id), *store.children(execution.id))
    (root,), (_, worker, other), associations, preferred, _ = _presentation(records, (), ())
    assert root.status == 'failed'
    assert root.children[0].children[0].key == child.id
    spans = {span.id: span for span in worker.spans}
    assert spans[2].parent_id == 1 and spans[3].parent_id == worker.root.id
    assert spans[2].start_ns == spans[3].start_ns
    assert worker.id != other.id and other.spans[1].id == spans[1].id
    assert associations[preferred[parent.id]] == parent.id
    assert associations[preferred[independent.id]] == independent.id
    assert (worker.id, worker.root.id) not in associations
    grouping = next(node for node in root.children if node.measurement == 'Grouping by source trace')
    assert grouping.duration_ms is None and grouping.children[0].share(grouping) is None


    # A selection within the projected trace retains its measurement.
    from recognition_lab.diagnostics.timeline_layout import Measurement
    from recognition_lab.diagnostics.timeline_panel import TimelinePanel
    from tests.support.qt import delete_widget

    panel = TimelinePanel()
    try:
        panel.set_historical(True)
        traces = (worker, other)
        panel.set_traces(traces, {item.id: execution.readable_id for item in traces})
        value = Measurement(0., other.root.duration_ms)
        panel.canvas._set_measurement(value)
        panel.select_span(*preferred[independent.id])
        assert panel.canvas.measurement == value
        panel.select_span(*preferred[parent.id])
        assert panel.canvas.measurement is None
        panel.select_span(*preferred[independent.id])
        assert panel.canvas.measurement is None
    finally:
        delete_widget(panel)
