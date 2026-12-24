"""Performance Inspector presentation of recorded tensor metadata."""
from math import prod

from PIL import Image
import pytest

from recognition_lab.diagnostics.performance_panel import PerformancePanel
from recognition_lab.diagnostics.performance_tree import PerformanceNode, trace_node
from recognition_lab.diagnostics.timeline_panel import TimelinePanel
from recognition_lab.recognition.trace import ExecutionTrace, TensorMetadata, TraceRecorder, TraceSpan
from recognition_lab.recognition.results import RecognitionResult
from tests.integration.test_capture_continuation import window
from tests.integration.test_performance_panel import find
from tests.integration.test_recognition_history import prepare, recognition_executions
from tests.support.operations import deliver
from tests.support.qt import delete_widget


def metadata(name, shape, dtype='float32', layout='NCHW', device='cpu'):
    sizes = {'float32': 4, 'float16': 2, 'int64': 8, 'bool': 1, 'uint8': 1}
    return TensorMetadata(name, tuple(shape), dtype, device, prod(shape) * sizes[dtype], layout)


def child_fields(item):
    return {item.child(index).text(0): item.child(index).text(1) for index in range(item.childCount())}


def top_fields(tree):
    return {tree.topLevelItem(index).text(0): tree.topLevelItem(index).text(1)
            for index in range(tree.topLevelItemCount())}


def panel_for(node, parent=None):
    panel = PerformancePanel()
    panel.set_executions((node,), ())
    panel.inspector.set_node(node, parent)
    return panel


def test_forward_inspector_groups_multiple_tensors_and_layout_dimensions(app):
    trace = ExecutionTrace('t', (
        TraceSpan(0, None, 'Geometry API', 0, 10_000_000, 1, 'worker', 'completed', device='cpu'),
        TraceSpan(1, 0, 'Geometry model forward (host call)', 1_000_000, 9_000_000, 1, 'worker', 'completed',
                  inputs=8, passes=1, device='cpu',
                  input_tensors=(metadata('images', (8, 4, 256, 256)),
                                 metadata('mask', (8, 256, 256), dtype='bool', layout=None)),
                  output_tensors=(metadata('phase_logits', (8, 9, 256, 256)),
                                  metadata('summary', (8, 9), layout='NC')),
                  forward_subsystem='geometry', forward_operation='compact'),
    ))
    panel = PerformancePanel()
    try:
        panel.set_executions((trace_node(trace),), (trace,))
        item = find(panel.tree, 'Geometry model forward (host call)')
        panel.tree.setCurrentItem(item)
        properties = panel.inspector.properties
        fields = top_fields(properties)
        for name in ('Execution ID', 'Measurement', 'Wall time', 'Share of parent', 'Model inputs',
                     'Forward passes', 'Status', 'Start offset', 'End offset', 'Thread', 'Thread ID',
                     'Device', 'Error type'):
            assert name in fields
        images = find(properties, 'Input tensor: images')
        assert images.isExpanded()
        values = child_fields(images)
        assert values == {
            'Shape': '(8, 4, 256, 256)', 'Layout': 'NCHW', 'Batch size': '8', 'Channels': '4',
            'Height': '256', 'Width': '256', 'Data type': 'float32', 'Device': 'cpu',
            'Elements': '2,097,152', 'Logical size': '8 MiB',
        }
        mask = child_fields(find(properties, 'Input tensor: mask'))
        assert mask['Shape'] == '(8, 256, 256)' and mask['Layout'] == 'Unavailable'
        assert mask['Data type'] == 'bool' and mask['Logical size'] == '512 KiB'
        assert not {'Batch size', 'Channels', 'Height', 'Width'} & set(mask)
        assert find(properties, 'Output tensor: phase_logits').text(0) == 'Output tensor: phase_logits'
        summary = child_fields(find(properties, 'Output tensor: summary'))
        assert summary['Layout'] == 'NC' and summary['Batch size'] == '8'
        assert not {'Channels', 'Height', 'Width'} & set(summary)
    finally:
        delete_widget(panel.explorer)
        delete_widget(panel.inspector)


def test_parent_inspector_groups_shapes_samples_and_subsystems(app):
    def forward(key, name, batch, shape=None, *, subsystem, operation, inputs=None, outputs=None):
        shape = shape or (batch, 3, 16, 16)
        return PerformanceNode(
            key, name, '', inputs=batch, passes=1,
            forward_subsystem=subsystem, forward_operation=operation,
            input_tensors=inputs if inputs is not None else (metadata('images', shape),),
            output_tensors=outputs if outputs is not None else (metadata('logits', (batch, 9, 16, 16)),),
        )

    def cell_forward(key, batch):
        return forward(key, 'Cell model forward (host call)', batch,
                       subsystem='cell', operation='full_board',
                       inputs=(metadata('images', (batch, 3, 48, 48)),
                               metadata('board_offsets', (2,), dtype='int64', layout=None)),
                       outputs=(metadata('surface_logits', (batch, 2), layout='NC'),))

    geometry_forward = forward(
        'g', 'Geometry model forward (host call)', 1, (3, 3, 16, 16),
        subsystem='geometry', operation='compact',
        inputs=(metadata('images', (3, 3, 16, 16)),),
    )
    numeric_forward = forward(
        'n', 'Numeric model forward (host call)', 1,
        subsystem='numeric', operation='ctc',
        inputs=(metadata('images', (1, 3, 8, 12)),
                metadata('widths', (1,), dtype='int64', layout='N')),
        outputs=(metadata('logits', (1, 12, 13), layout='NTC'),),
    )
    root = PerformanceNode('root', 'Run All', '', children=(
        PerformanceNode('det', 'Detection stage', '',
                        children=(forward('d', 'Detection model forward (host call)', 2,
                                          subsystem='detection', operation='predict'),)),
        PerformanceNode('geo', 'Geometry stage', '', children=(geometry_forward,)),
        PerformanceNode('cell', 'Cell recognition stage', '',
                        children=(cell_forward('c1', 128), cell_forward('c2', 128), cell_forward('c3', 44))),
        PerformanceNode('num', 'Numeric recognition stage', '', children=(numeric_forward,)),
    ))
    panel = panel_for(root)
    try:
        props = panel.inspector.properties
        fields = top_fields(props)
        assert fields['Model inputs'] == '—'
        assert fields['Forward passes'] == '6 (derived)'
        assert fields['Detection model inputs'] == '2 (derived)'
        assert fields['Geometry model inputs'] == '1 (derived)'
        assert fields['Cell model inputs'] == '300 (derived)'
        assert fields['Numeric model inputs'] == '1 (derived)'
        cell_item = find(panel.tree, 'Cell recognition stage')
        assert (cell_item.text(3), cell_item.text(4)) == ('300 (derived)', '3 (derived)')
        geometry_item = find(panel.tree, 'Geometry stage')
        assert (geometry_item.text(3), geometry_item.text(4)) == ('1 (derived)', '1 (derived)')

        labels = {props.topLevelItem(index).text(0) for index in range(props.topLevelItemCount())}
        assert 'Model input distribution · Detection · Detection model forward (host call)' in labels
        assert 'Model input distribution · Geometry · Geometry model forward (host call)' in labels
        assert 'Model input distribution · Cell · Cell model forward (host call)' in labels
        assert 'Model input distribution · Numeric · Numeric model forward (host call)' in labels
        cell_label = next(label for label in labels if label.startswith('Model input distribution · Cell'))
        cell_group = next(props.topLevelItem(index) for index in range(props.topLevelItemCount())
                          if props.topLevelItem(index).text(0) == cell_label)
        assert cell_group.isExpanded()
        assert cell_group.childCount() == 3
        signatures = {(cell_group.child(index).text(0), cell_group.child(index).text(1)):
                      cell_group.child(index) for index in range(cell_group.childCount())}
        assert ('images', '(128, 3, 48, 48) × 2') in signatures
        assert ('images', '(44, 3, 48, 48) × 1') in signatures
        large = signatures['images', '(128, 3, 48, 48) × 2']
        assert not large.isExpanded()
        expanded = child_fields(large)
        assert expanded['Shape'] == '(128, 3, 48, 48)'
        assert expanded['Layout'] == 'NCHW'
        assert expanded['Batch size'] == '128' and expanded['Channels'] == '3'
        assert expanded['Height'] == '48' and expanded['Width'] == '48'
        assert expanded['Data type'] == 'float32' and expanded['Device'] == 'cpu'
        assert expanded['Elements'] == '884,736' and expanded['Logical size'] == '3.38 MiB'
        assert expanded['Occurrences'] == '2' and expanded['Sample total'] == '256'
        offsets = signatures['board_offsets', '(2,) × 3']
        assert not offsets.isExpanded()
        offset_fields = child_fields(offsets)
        assert offset_fields['Shape'] == '(2,)' and offset_fields['Layout'] == 'Unavailable'
        assert offset_fields['Data type'] == 'int64' and offset_fields['Logical size'] == '16 B'
        assert offset_fields['Occurrences'] == '3' and 'Sample total' not in offset_fields
        output_label = next(label for label in labels
                            if label.startswith('Model output distribution · Cell'))
        output_group = next(props.topLevelItem(index) for index in range(props.topLevelItemCount())
                            if props.topLevelItem(index).text(0) == output_label)
        assert output_group.isExpanded()
        assert sorted(output_group.child(index).text(1) for index in range(2)) == [
            '(128, 2) × 2', '(44, 2) × 1']
        assert all(not output_group.child(index).isExpanded() for index in range(2))
    finally:
        delete_widget(panel.explorer)
        delete_widget(panel.inspector)


def test_inspector_missing_partial_failed_and_non_inference_presentations(app):
    panel = PerformancePanel()
    try:
        # Ordinary operation without model workload keeps its presentation.
        ordinary = PerformanceNode('open', 'Open Image', 'Ordinary operation', duration_ms=5.,
                                   details=(('Thread', 'main'),))
        panel.set_executions((ordinary,), ())
        labels = {panel.inspector.properties.topLevelItem(index).text(0)
                  for index in range(panel.inspector.properties.topLevelItemCount())}
        assert labels == {'Execution ID', 'Measurement', 'Wall time', 'Share of parent',
                          'Model inputs', 'Forward passes', 'Thread'}

        # Failed forward: inputs exist, outputs are not fabricated.
        failed = PerformanceNode(
            'failed', 'Geometry model forward (host call)', '', status='failed', inputs=2, passes=1,
            forward_subsystem='geometry', forward_operation='compact',
            input_tensors=(metadata('images', (2, 3, 8, 8)),), output_tensors=None,
        )
        root = PerformanceNode('root', 'Geometry API', '', children=(failed,))
        panel.set_executions((root,), ())
        panel.inspector.set_node(failed, root)
        props = panel.inspector.properties
        image_group = find(props, 'Input tensor: images')
        assert image_group.childCount() > 0 and image_group.isExpanded()
        fields = top_fields(props)
        assert fields['Output tensor metadata'] == 'Unavailable'

        # Missing metadata on an inference operation is indicated explicitly.
        missing = PerformanceNode('missing', 'Cell model forward (host call)', '',
                                  forward_subsystem='cell', forward_operation='full_board')
        panel.inspector.set_node(missing)
        fields = top_fields(panel.inspector.properties)
        assert fields['Input tensor metadata'] == 'Unavailable'
        assert fields['Output tensor metadata'] == 'Unavailable'

        # Coverage is tracked independently for input and output metadata.
        present = PerformanceNode('present', 'Cell model forward (host call)', '',
                                  forward_subsystem='cell', forward_operation='full_board',
                                  input_tensors=(metadata('images', (4, 3, 32, 32)),),
                                  output_tensors=(metadata('visible_logits', (4, 16), layout='NC'),))
        partial = PerformanceNode('partial', 'Cell recognition API', '',
                                  children=(present, missing))
        panel.set_executions((partial,), ())
        fields = top_fields(panel.inspector.properties)
        assert fields['Input tensor metadata coverage'] == '1 / 2 forward operations'
        assert fields['Output tensor metadata coverage'] == '1 / 2 forward operations'

        output_only_missing = PerformanceNode('partial-output', 'Cell recognition API', '',
                                              children=(present, present, failed))
        panel.set_executions((output_only_missing,), ())
        fields = top_fields(panel.inspector.properties)
        assert 'Input tensor metadata coverage' not in fields
        assert fields['Output tensor metadata coverage'] == '2 / 3 forward operations'

        complete = PerformanceNode('complete', 'Cell recognition API', '',
                                   children=(present, present))
        panel.set_executions((complete,), ())
        fields = top_fields(panel.inspector.properties)
        assert 'Input tensor metadata coverage' not in fields
        assert 'Output tensor metadata coverage' not in fields

        only_missing = PerformanceNode('none', 'Cell recognition API', '', children=(missing,))
        panel.set_executions((only_missing,), ())
        fields = top_fields(panel.inspector.properties)
        assert fields['Tensor workload'] == 'Unavailable (1 forward operation(s))'
        assert fields['Input tensor metadata coverage'] == '0 / 1 forward operations'
        assert fields['Output tensor metadata coverage'] == '0 / 1 forward operations'
    finally:
        delete_widget(panel.explorer)
        delete_widget(panel.inspector)


def test_historical_inspector_retains_original_metadata_after_subsequent_recognition(app, window, tmp_path):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    pipeline = window.pipeline

    def detection_trace(batch):
        return ExecutionTrace(f'trace-{batch}', (
            TraceSpan(0, None, 'Detection API', 0, 2_000_000, 1, 'worker', 'completed', device='cpu'),
            TraceSpan(1, 0, 'Detection model forward (host call)', 500_000, 1_500_000, 1, 'worker',
                      'completed', inputs=batch, passes=1, device='cpu',
                      input_tensors=(metadata('images', (batch, 3, 16, 16)),),
                      output_tensors=(metadata('predictions', (batch, 84, 210), layout=None),),
                      forward_subsystem='detection', forward_operation='predict'),
        ))

    pipeline.detect = lambda *args: RecognitionResult(execution_trace=detection_trace(2))
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    first, = recognition_executions(store, context)
    pipeline.detect = lambda *args: RecognitionResult(execution_trace=detection_trace(5))
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    assert len(recognition_executions(store, context)) == 2

    panel = window.performance_panel
    assert window.history_panel.select_record(first.id)
    key = next(key for key, (node, _, _) in panel._nodes.items()
               if node.label == 'Detection model forward (host call)' and node.input_tensors)
    panel.select_key(key)
    props = panel.inspector.properties
    image_group = find(props, 'Input tensor: images')
    assert child_fields(image_group)['Batch size'] == '2'
    assert child_fields(image_group)['Shape'] == '(2, 3, 16, 16)'
    forward_node = panel._nodes[key][0]
    parent_key = next(parent_key for parent_key, (node, _, _) in panel._nodes.items()
                      if any(child is forward_node for child in node.children))
    assert panel._nodes[parent_key][0].label.startswith('Detection API')
    panel.select_key(parent_key)
    ancestor_fields = top_fields(panel.inspector.properties)
    assert ancestor_fields['Model inputs'] == '2 (derived)'
    assert ancestor_fields['Forward passes'] == '1 (derived)'
    assert panel._items[parent_key].text(3) == '2 (derived)'
    # Subsequent live recognition has different metadata but does not rewrite History.
    window.history_panel.return_to_live()
    live_key = next(key for key, (node, _, _) in panel._nodes.items()
                    if node.label == 'Detection model forward (host call)' and node.input_tensors
                    and node.input_tensors[0].shape[0] == 5)
    panel.show_operation(live_key)
    live_group = find(panel.inspector.properties, 'Input tensor: images')
    assert child_fields(live_group)['Batch size'] == '5'


def test_timeline_selection_uses_same_recorded_tensor_metadata(app):
    recorder = TraceRecorder()
    with recorder.span('Geometry API') as root:
        with recorder.span('Geometry model forward (host call)', inputs=1, passes=1,
                           forward_subsystem='geometry', forward_operation='compact',
                           input_tensors=(metadata('images', (1, 3, 16, 16)),),
                           output_tensors=(metadata('phase_logits', (1, 9, 16, 16)),)):
            pass
    trace = recorder.snapshot()
    panel, timeline = PerformancePanel(), TimelinePanel()
    try:
        panel.bind_timeline(timeline)
        panel.set_executions((trace_node(trace),), (trace,))
        panel.select_trace_span(trace.id, 1)
        assert panel.inspector.title.text() == 'Geometry model forward (host call)'
        image_group = find(panel.inspector.properties, 'Input tensor: images')
        assert child_fields(image_group)['Shape'] == '(1, 3, 16, 16)'
        assert timeline.selected_identity == (trace.id, 1)
    finally:
        delete_widget(timeline)
        delete_widget(panel.explorer)
        delete_widget(panel.inspector)
