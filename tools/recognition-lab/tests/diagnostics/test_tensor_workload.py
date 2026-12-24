"""Tensor metadata, forward instrumentation and workload aggregation without Qt."""
from dataclasses import FrozenInstanceError
import gc
import weakref
from math import prod
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from cell_recognition.checkpoints import LoadedModel, TORCH_EXTRACTOR
from cell_recognition.inference import recognize_board
from cell_recognition.models import ModelSpec, create_model
from cell_recognition.models.architecture import (
    ADAPTIVE_SURFACE_FILM_ARCHITECTURE, ADAPTIVE_SURFACE_PROTO_ARCHITECTURE,
    BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE, INDEPENDENT_ARCHITECTURE,
)
from grid_geometry.recognition.predictor import ModelPredictor
from numeric_recognition.inference import recognize_numeric
from recognition_lab.diagnostics.performance_tensors import (
    format_bytes, is_forward_node, summarize_tensor_workload, workload_totals,
)
from recognition_lab.diagnostics.performance_tree import trace_node
from recognition_lab.recognition.pipeline import _detection_predictor
from recognition_lab.recognition.trace import (
    ExecutionTrace, TensorMetadata, TraceRecorder, TraceSpan, describe_tensor,
    trace_context, trace_scope,
)


def metadata(name, shape, dtype='float32', layout='NCHW', device='cpu'):
    sizes = {'float32': 4, 'float16': 2, 'int64': 8, 'bool': 1, 'uint8': 1}
    return TensorMetadata(name, tuple(shape), dtype, device, prod(shape) * sizes[dtype], layout)


def forward_span(name, inputs=(), outputs=(), *, span_inputs=None, span_passes=1, status='completed',
                 error_type=None, subsystem='cell', operation='full_board'):
    return TraceSpan(0, None, name, 0, 1_000_000, 1, 'worker', status, error_type,
                     inputs=span_inputs, passes=span_passes, device='cpu',
                     input_tensors=tuple(inputs) if inputs is not None else None,
                     output_tensors=tuple(outputs) if outputs is not None else None,
                     forward_subsystem=subsystem, forward_operation=operation)


def test_tensor_metadata_is_immutable_and_retains_no_tensor():
    tensor = torch.zeros((2, 3, 4, 4), dtype=torch.float16)
    reference = weakref.ref(tensor)
    value = describe_tensor(tensor, 'images', 'NCHW')
    assert isinstance(value, TensorMetadata)
    assert (value.name, value.shape, value.layout, value.dtype, value.device) == (
        'images', (2, 3, 4, 4), 'NCHW', 'float16', 'cpu')
    assert (value.elements, value.batch_size, value.channels, value.height, value.width) == (96, 2, 3, 4, 4)
    assert value.logical_size_bytes == 96 * 2
    with pytest.raises(FrozenInstanceError):
        value.name = 'changed'
    del tensor
    gc.collect()
    assert reference() is None


def test_arbitrary_ranks_layouts_and_dtype_logical_sizes():
    scalar = describe_tensor(torch.tensor(1.0), 'score', None)
    assert scalar.shape == () and scalar.elements == 1 and scalar.logical_size_bytes == 4
    assert scalar.batch_size is scalar.channels is scalar.height is scalar.width is None
    one_dimensional = describe_tensor(torch.zeros(5, dtype=torch.int64), 'widths', 'N')
    assert (one_dimensional.shape, one_dimensional.batch_size, one_dimensional.elements) == ((5,), 5, 5)
    assert one_dimensional.logical_size_bytes == 40
    sequence = describe_tensor(torch.zeros((2, 7, 13)), 'logits', 'NTC')
    assert (sequence.batch_size, sequence.channels, sequence.height, sequence.width) == (2, None, None, None)
    assert sequence.logical_size_bytes == 2 * 7 * 13 * 4
    nhwc = describe_tensor(torch.zeros((2, 4, 5, 3)), 'images', 'NHWC')
    assert (nhwc.batch_size, nhwc.height, nhwc.width, nhwc.channels) == (2, 4, 5, 3)
    unknown = describe_tensor(torch.zeros((2, 3, 4)), 'aux', None)
    assert (unknown.layout, unknown.batch_size, unknown.channels, unknown.height, unknown.width) == (
        None, None, None, None, None)
    boolean = describe_tensor(torch.zeros(4, dtype=torch.bool), 'mask', None)
    assert boolean.logical_size_bytes == 4
    integers = describe_tensor(torch.zeros((3, 4), dtype=torch.uint8), 'values', None)
    assert integers.logical_size_bytes == 12
    assert [format_bytes(value) for value in (500, 1024, 1536, 8 * 1024 ** 2)] == [
        '500 B', '1 KiB', '1.5 KiB', '8 MiB']


def test_inactive_tracing_does_not_collect_metadata():
    class PoisonTensor:
        def __getattr__(self, name):
            raise AssertionError(f'accessed {name} while tracing was inactive')

    assert trace_scope.describe_tensor(PoisonTensor(), 'images', 'NCHW') is None
    assert trace_scope.describe_tensors((('images', PoisonTensor(), 'NCHW'),)) is None
    with TraceRecorder().span('root'):
        pass
    assert trace_scope.describe_tensor(PoisonTensor(), 'images', 'NCHW') is None
    assert trace_scope.describe_tensors((('images', PoisonTensor(), 'NCHW'),)) is None


def test_geometry_actual_batches_metadata_and_existing_counts():
    class SmallModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.zeros(()))

        def forward(self, tensor):
            return tensor.new_zeros((tensor.shape[0], 9, *tensor.shape[-2:]))

    recorder = TraceRecorder()
    with recorder.span('Geometry API') as root:
        with trace_context(recorder, root):
            predictor = ModelPredictor(SmallModel().eval(), torch.device('cpu'), batch_size=2, trace=trace_scope)
            canvases = tuple(np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(5))
            masks = tuple(np.ones((8, 8), dtype=bool) for _ in range(5))
            outputs = predictor(canvases, masks)
    assert len(outputs) == 5
    assert predictor.calls == 5 and predictor.forward_passes == 3
    trace = recorder.snapshot()
    forwards = [span for span in trace.spans if span.name == 'Geometry model forward (host call)']
    assert [(span.inputs, span.passes) for span in forwards] == [(2, 1), (2, 1), (1, 1)]
    assert [span.input_tensors[0].shape for span in forwards] == [
        (2, 3, 8, 8), (2, 3, 8, 8), (1, 3, 8, 8)]
    assert all(span.input_tensors[0].name == 'images' and span.input_tensors[0].layout == 'NCHW'
               for span in forwards)
    assert all(span.output_tensors[0].name == 'phase_logits' and span.output_tensors[0].shape[1] == 9
               for span in forwards)
    summary = summarize_tensor_workload(trace_node(trace))
    inputs = [item for item in summary.summaries if item.role == 'Input']
    assert len(inputs) == 1 and inputs[0].category == 'Geometry'
    groups = inputs[0].groups
    assert [(group.metadata.shape, group.occurrences, group.samples) for group in groups] == [
        ((2, 3, 8, 8), 2, 4), ((1, 3, 8, 8), 1, 1)]


@pytest.mark.parametrize('architecture', [
    INDEPENDENT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE,
    ADAPTIVE_SURFACE_FILM_ARCHITECTURE, ADAPTIVE_SURFACE_PROTO_ARCHITECTURE,
])
def test_cell_architecture_forward_metadata_and_counts(architecture):
    spec = ModelSpec(architecture=architecture)
    loaded = LoadedModel(create_model(spec).eval(), spec, {
        'extraction_implementation': TORCH_EXTRACTOR,
        'preprocessing': {'extraction_method': 'hybrid'},
    })
    image = (np.arange(40 * 40 * 3, dtype=np.uint32) % 251).astype(np.uint8).reshape(40, 40, 3)
    recorder = TraceRecorder()
    with recorder.span('Cell recognition API') as root:
        with trace_context(recorder, root):
            result = recognize_board(loaded, image, [0., 20., 40.], [0., 20., 40.], trace=trace_scope)
    assert result.visible_predictions.shape == (2, 2)
    trace = recorder.snapshot()
    forward, = [span for span in trace.spans if span.name == 'Cell model forward (host call)']
    assert (forward.inputs, forward.passes) == (4, 1)
    names = [item.name for item in forward.input_tensors]
    contextual = architecture != INDEPENDENT_ARCHITECTURE and architecture != DUAL_HEAD_ARCHITECTURE
    assert names == (['images', 'board_offsets', 'extraction_valid'] if contextual else ['images'])
    assert forward.input_tensors[0].layout == 'NCHW' and forward.input_tensors[0].batch_size == 4
    output_names = [item.name for item in forward.output_tensors]
    if architecture == INDEPENDENT_ARCHITECTURE:
        assert output_names == ['visible_logits']
    else:
        assert output_names[:2] == ['surface_logits', 'content_logits']
        if architecture == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE:
            assert 'reference_mask' in output_names and 'consistency_logits' in output_names
    summary = summarize_tensor_workload(trace_node(trace))
    image_group = next(group for summary_item in summary.summaries if summary_item.role == 'Input'
                       for group in summary_item.groups if group.metadata.name == 'images')
    assert (image_group.occurrences, image_group.samples) == (1, 4)
    auxiliary = [group for summary_item in summary.summaries if summary_item.role == 'Input'
                 for group in summary_item.groups if group.metadata.name != 'images']
    assert all(group.samples is None for group in auxiliary)


def test_cell_film_bypass_records_only_actual_model_inputs():
    spec = ModelSpec(architecture=ADAPTIVE_SURFACE_FILM_ARCHITECTURE)
    loaded = LoadedModel(create_model(spec).eval(), spec, {
        'extraction_implementation': TORCH_EXTRACTOR,
        'preprocessing': {'extraction_method': 'hybrid'},
    })
    image = (np.arange(40 * 40 * 3, dtype=np.uint32) % 251).astype(np.uint8).reshape(40, 40, 3)
    recorder = TraceRecorder()
    with recorder.span('Cell recognition API') as root:
        with trace_context(recorder, root):
            recognize_board(loaded, image, [0., 20., 40.], [0., 20., 40.], trace=trace_scope,
                            bypass_surface_context=True)
    forward, = [span for span in recorder.snapshot().spans if span.name == 'Cell model forward (host call)']
    assert [item.name for item in forward.input_tensors] == ['images']
    assert [item.name for item in forward.output_tensors] == ['surface_logits', 'content_logits']


def test_numeric_actual_inputs_outputs_and_auxiliary_widths():
    from numeric_recognition.labels import CTC_BLANK_INDEX

    class FixedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.zeros(()))

        def forward(self, images, widths):
            logits = torch.full((1, images.shape[-1], 13), -10., device=images.device)
            logits[..., CTC_BLANK_INDEX] = 10.
            return logits

    recorder = TraceRecorder()
    with recorder.span('Numeric recognition API') as root:
        with trace_context(recorder, root):
            result = recognize_numeric(FixedModel(), Image.new('RGB', (12, 8)), trace=trace_scope)
    assert result.text == '' and result.frame_logits.shape == (12, 13)
    forward, = [span for span in recorder.snapshot().spans if span.name == 'Numeric model forward (host call)']
    assert (forward.inputs, forward.passes) == (1, 1)
    assert [(item.name, item.shape, item.layout, item.dtype) for item in forward.input_tensors] == [
        ('images', (1, 3, 8, 12), 'NCHW', 'float32'),
        ('widths', (1,), 'N', 'int64')]
    assert [(item.name, item.shape, item.layout) for item in forward.output_tensors] == [
        ('logits', (1, 12, 13), 'NTC')]
    summary = summarize_tensor_workload(trace_node(recorder.snapshot()))
    image = next(group for item in summary.summaries if item.role == 'Input'
                 for group in item.groups if group.metadata.name == 'images')
    widths = next(group for item in summary.summaries if item.role == 'Input'
                  for group in item.groups if group.metadata.name == 'widths')
    assert (image.occurrences, image.samples) == (1, 1)
    assert (widths.occurrences, widths.samples) == (1, None)


def test_failed_forward_retains_inputs_without_fabricated_outputs():
    class FailingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.zeros(()))

        def forward(self, tensor):
            raise RuntimeError('forward failed')

    recorder = TraceRecorder()
    with recorder.span('Geometry API') as root:
        with trace_context(recorder, root):
            predictor = ModelPredictor(FailingModel().eval(), torch.device('cpu'), trace=trace_scope)
            with pytest.raises(RuntimeError, match='forward failed'):
                predictor((np.zeros((8, 8, 3), np.uint8),), (np.ones((8, 8), bool),))
    trace = recorder.snapshot()
    forward, = [span for span in trace.spans if span.name == 'Geometry model forward (host call)']
    assert forward.status == 'failed' and forward.error_type == 'RuntimeError'
    assert [item.name for item in forward.input_tensors] == ['images']
    assert forward.output_tensors is None
    assert predictor.forward_passes == 0
    assert (forward.forward_subsystem, forward.forward_operation) == ('geometry', 'compact')
    summary = summarize_tensor_workload(trace_node(trace))
    assert (summary.forward_count, summary.input_metadata_count, summary.output_metadata_count) == (1, 1, 0)
    assert (summary.input_missing_count, summary.output_missing_count) == (0, 1)
    assert [item.role for item in summary.summaries] == ['Input']


def test_parent_aggregation_shape_groups_samples_and_nested_counts():
    root = TraceSpan(0, None, 'Cell recognition API', 0, 10_000_000, 1, 'worker', 'completed')
    stage = TraceSpan(1, 0, 'Stage', 0, 9_000_000, 1, 'worker', 'completed')
    spans = [root, stage]
    for index, (batch, next_id) in enumerate(((128, 2), (128, 4), (44, 6))):
        image = metadata('images', (batch, 3, 48, 48), layout='NCHW')
        offsets = metadata('board_offsets', (2,), dtype='int64', layout=None)
        logits = metadata('surface_logits', (batch, 2), layout='NC')
        forward = TraceSpan(next_id, 1, 'Cell model forward (host call)', index * 1_000_000,
                            index * 1_000_000 + 500_000, 1, 'worker', 'completed',
                            inputs=batch, passes=1, device='cpu',
                            input_tensors=(image, offsets), output_tensors=(logits,),
                            forward_subsystem='cell', forward_operation='full_board')
        spans.append(forward)
    trace_node_value = trace_node(ExecutionTrace('trace', tuple(spans)))
    summary = summarize_tensor_workload(trace_node_value)
    assert (summary.forward_count, summary.input_metadata_count, summary.output_metadata_count) == (3, 3, 3)
    inputs = [item for item in summary.summaries if item.role == 'Input']
    outputs = [item for item in summary.summaries if item.role == 'Output']
    assert len(inputs) == 1 and len(outputs) == 1
    image_groups = [group for group in inputs[0].groups if group.metadata.name == 'images']
    auxiliary_groups = [group for group in inputs[0].groups if group.metadata.name == 'board_offsets']
    assert [(group.metadata.shape, group.occurrences, group.samples) for group in image_groups] == [
        ((128, 3, 48, 48), 2, 256), ((44, 3, 48, 48), 1, 44)]
    assert all(group.samples is None for group in auxiliary_groups)
    assert [group.occurrences for group in outputs[0].groups] == [2, 1]
    assert all(group.samples is None for group in outputs[0].groups)
    # Selecting the nested stage or the root counts each forward span once.
    for node in (trace_node_value, trace_node_value.children[0]):
        nested = summarize_tensor_workload(node)
        assert nested.forward_count == 3
        assert sum(group.occurrences for item in nested.summaries if item.role == 'Input'
                   for group in item.groups if group.metadata.name == 'images') == 3


def test_subsystem_separation_and_missing_workload():
    from recognition_lab.diagnostics.performance_tree import PerformanceNode

    def node(key, label, children=(), **kwargs):
        return PerformanceNode(key, label, '', children=tuple(children), **kwargs)

    def forward(key, label, batch, subsystem, operation='predict'):
        return node(
            key, label, forward_subsystem=subsystem, forward_operation=operation,
            input_tensors=(metadata('images', (batch, 3, 16, 16)),),
            output_tensors=(metadata('logits', (batch, 9, 16, 16)),), inputs=batch, passes=1)
    root = node('run', 'Run All', children=(
        node('det', 'Detection stage', (forward('d', 'Detection model forward (host call)', 2, 'detection'),)),
        node('geo', 'Geometry stage', (forward('g', 'Geometry model forward (host call)', 3, 'geometry', 'compact'),)),
        node('cell', 'Cell recognition stage', (forward('c', 'Cell model forward (host call)', 4, 'cell', 'full_board'),)),
        node('num', 'Numeric recognition stage', (
            forward('n', 'Numeric model forward (host call)', 1, 'numeric', 'ctc'),
            node('plain', 'Numeric output materialization'),
        )),
    ))
    summary = summarize_tensor_workload(root)
    assert {item.category for item in summary.summaries} == {'Detection', 'Geometry', 'Cell', 'Numeric'}
    inputs = {item.category: item.groups[0] for item in summary.summaries if item.role == 'Input'}
    assert {key: (value.metadata.shape[0], value.samples) for key, value in inputs.items()} == {
        'Detection': (2, 2), 'Geometry': (3, 3), 'Cell': (4, 4), 'Numeric': (1, 1)}
    plain = summarize_tensor_workload(root.children[-1].children[-1])
    assert plain.forward_count == 0 and plain.summaries == ()
    missing_forward = node('f', 'Cell model forward (host call)', forward_subsystem='cell',
                           forward_operation='full_board')
    missing = node('missing', 'Cell recognition API', children=(missing_forward,))
    summary = summarize_tensor_workload(missing)
    assert (summary.forward_count, summary.input_metadata_count, summary.output_metadata_count) == (1, 0, 0)
    assert (summary.input_missing_count, summary.output_missing_count) == (1, 1)
    assert summary.summaries == ()


def test_explicit_forward_semantics_are_independent_of_display_labels():
    from recognition_lab.diagnostics.performance_tree import PerformanceNode, trace_node

    recorder = TraceRecorder()
    with recorder.span('Custom geometry step', inputs=1, passes=1,
                       forward_subsystem='geometry', forward_operation='compact',
                       input_tensors=(metadata('images', (1, 3, 8, 8)),),
                       output_tensors=(metadata('phase_logits', (1, 9, 8, 8)),)):
        pass
    node = trace_node(recorder.snapshot())
    assert is_forward_node(node)
    summary = summarize_tensor_workload(node, include_self=True)
    assert summary.summaries[0].category == 'Geometry'
    assert summary.summaries[0].operation == 'compact'
    assert summary.summaries[0].operation_label == 'Custom geometry step'

    unrelated = PerformanceNode('call', 'Helper (host call)', '',
                                input_tensors=(metadata('images', (1, 3, 8, 8)),))
    assert not is_forward_node(unrelated)
    assert summarize_tensor_workload(unrelated, include_self=True).forward_count == 0


def test_parent_workload_totals_are_derived_once_and_preserve_direct_values():
    from recognition_lab.diagnostics.performance_tree import PerformanceNode

    def forward(key, inputs, passes, subsystem='cell', operation='full_board'):
        return PerformanceNode(key, 'Cell model forward (host call)', '', inputs=inputs, passes=passes,
                               forward_subsystem=subsystem, forward_operation=operation)

    forward_node = forward('f', 736, 2)
    wrapper = PerformanceNode('wrapper', 'Forward (synchronized)', '', children=(forward_node,))
    stage = PerformanceNode('stage', 'Cell recognition stage', '', children=(wrapper,))
    totals = workload_totals(stage)
    assert (totals.inputs, totals.inputs_derived, totals.passes, totals.passes_derived) == (736, True, 2, True)
    assert totals.forward_count == 1
    assert workload_totals(wrapper).inputs == 736
    direct = workload_totals(forward_node)
    assert (direct.inputs, direct.inputs_derived, direct.passes, direct.passes_derived) == (736, False, 2, False)
    preserved = PerformanceNode('direct', 'Direct parent', '', inputs=99, passes=3, children=(forward_node,))
    totals = workload_totals(preserved)
    assert (totals.inputs, totals.inputs_derived, totals.passes, totals.passes_derived) == (99, False, 3, False)


def test_run_all_totals_keep_heterogeneous_inputs_separate_and_handle_incomplete_coverage():
    from recognition_lab.diagnostics.performance_tree import PerformanceNode

    def forward(key, subsystem, operation, inputs, passes, *, outputs=True):
        return PerformanceNode(
            key, f'{subsystem} forward', '', inputs=inputs, passes=passes,
            forward_subsystem=subsystem, forward_operation=operation,
            input_tensors=(metadata('images', (inputs, 3, 8, 8)),),
            output_tensors=(metadata('logits', (inputs, 2), layout='NC'),) if outputs else None,
        )

    forwards = (
        forward('d', 'detection', 'predict', 1, 1),
        forward('g', 'geometry', 'compact', 7, 6),
        forward('c1', 'cell', 'full_board', 480, 1),
        forward('c2', 'cell', 'full_board', 256, 1),
        forward('n', 'numeric', 'ctc', 3, 3, outputs=False),
    )
    root = PerformanceNode('run', 'Run All', '', children=forwards)
    totals = workload_totals(root)
    assert totals.inputs is None and not totals.inputs_derived
    assert totals.passes == 12 and totals.passes_derived
    assert totals.subsystem_inputs == (
        ('detection', 1), ('geometry', 7), ('cell', 736), ('numeric', 3))
    assert totals.forward_count == 5
    summary = summarize_tensor_workload(root)
    assert (summary.forward_count, summary.input_metadata_count, summary.output_metadata_count) == (5, 5, 4)
    assert (summary.input_missing_count, summary.output_missing_count) == (0, 1)
    missing_passes = PerformanceNode('incomplete', 'Stage', '', children=(
        PerformanceNode('a', 'a', '', inputs=2, passes=1, forward_subsystem='cell', forward_operation='full_board'),
        PerformanceNode('b', 'b', '', inputs=3, passes=None, forward_subsystem='cell', forward_operation='full_board'),
    ))
    totals = workload_totals(missing_passes)
    assert totals.inputs == 5 and totals.passes is None and not totals.passes_derived
    # Auxiliary tensors do not add model input counts.
    numeric = PerformanceNode(
        'num', 'Numeric model forward (host call)', '', inputs=1, passes=1,
        forward_subsystem='numeric', forward_operation='ctc',
        input_tensors=(metadata('images', (1, 3, 8, 12)),
                       metadata('widths', (1,), dtype='int64', layout='N')),
    )
    numeric_parent = PerformanceNode('parent', 'Numeric stage', '', children=(numeric,))
    assert workload_totals(numeric_parent).inputs == 1


def test_history_payload_keeps_original_tensor_metadata():
    from recognition_lab.execution import Lifecycle
    from recognition_lab.history import HistoryRepository
    from recognition_lab.inspection.history_timeline import _presentation

    repository = HistoryRepository()
    store = repository.store
    context = store.create_input_context(repository.session.id, source_type='test', source_description='test')
    execution = store.create_execution(context.id, 'Detection API')
    store.transition(execution.id, Lifecycle.RUNNING)
    first = ExecutionTrace('first', (
        TraceSpan(0, None, 'Detection API', 0, 1000, 1, 'worker', 'completed'),
        TraceSpan(1, 0, 'Detection model forward (host call)', 1, 100, 1, 'worker', 'completed',
                  inputs=2, passes=1, device='cpu',
                  input_tensors=(metadata('images', (2, 3, 16, 16)),),
                  output_tensors=(metadata('predictions', (2, 84, 210), layout=None),),
                  forward_subsystem='detection', forward_operation='predict'),
    ))
    reference = repository.record_result_payload(context.id, 'recognition_trace', first, producer_id=execution.id)
    store.transition(execution.id, Lifecycle.COMPLETED)
    second = ExecutionTrace('second', (
        TraceSpan(0, None, 'Detection API', 0, 1000, 1, 'worker', 'completed'),
        TraceSpan(1, 0, 'Detection model forward (host call)', 1, 100, 1, 'worker', 'completed',
                  inputs=5, passes=1, device='cpu',
                  input_tensors=(metadata('images', (5, 3, 16, 16)),),
                  output_tensors=(metadata('predictions', (5, 84, 210), layout=None),),
                  forward_subsystem='detection', forward_operation='predict'),
    ))
    repository.record_result_payload(context.id, 'recognition_trace', second, producer_id=execution.id)
    retained = repository.payload(reference.id)
    assert retained == first and retained is not first
    roots, traces, *_ = _presentation((store.get(execution.id),), (), [(execution.id, retained)])
    forward = next(node for node in roots[0].children[0].children
                   if node.span_id == 1 and node.label == 'Detection model forward (host call)')
    assert forward.input_tensors[0].shape == (2, 3, 16, 16)
    assert (forward.forward_subsystem, forward.forward_operation) == ('detection', 'predict')
    assert workload_totals(roots[0]).passes == 1
    assert next(trace for trace in traces if trace.id.startswith('measured:')).spans[1].input_tensors[0].shape == (2, 3, 16, 16)


def test_detection_predictor_repeated_instrumentation_failure_and_output_contracts():
    from ultralytics.models.yolo.detect import DetectionPredictor

    predictor_class = _detection_predictor()
    assert predictor_class is _detection_predictor()
    assert issubclass(predictor_class, DetectionPredictor)

    class FakeModel:
        base_model = True

        def __init__(self, mode='tensor'):
            self.mode = mode
            self.calls = 0

        def __call__(self, im, *args, **kwargs):
            self.calls += 1
            if self.mode == 'fail':
                raise RuntimeError('detector failed')
            predictions = torch.zeros((im.shape[0], 84, 210), device=im.device)
            if self.mode == 'tensor':
                return predictions
            if self.mode == 'structured':
                raw = {
                    'boxes': torch.zeros((im.shape[0], 4, 210), device=im.device),
                    'scores': torch.zeros((im.shape[0], 80, 210), device=im.device),
                    'feats': [torch.zeros((im.shape[0], 16, 8, 8), device=im.device),
                              torch.zeros((im.shape[0], 32, 4, 4), device=im.device)],
                }
                return [predictions, raw]
            if self.mode == 'nested':
                branch = {
                    'boxes': torch.zeros((im.shape[0], 4, 210), device=im.device),
                    'scores': torch.zeros((im.shape[0], 80, 210), device=im.device),
                    'feats': torch.zeros((im.shape[0], 16, 8, 8), device=im.device),
                }
                return [predictions, {'one2many': branch, 'one2one': branch}]
            if self.mode == 'unsupported':
                return [predictions, {'unexpected': torch.zeros(1)}]
            return [predictions, object()]

    def predictor(mode):
        value = object.__new__(predictor_class)
        value.model = FakeModel(mode)
        value.device = torch.device('cpu')
        value.source_type = SimpleNamespace(tensor=False)
        value.args = SimpleNamespace(augment=False, embed=None, visualize=False)
        return value

    def run(instance):
        recorder = TraceRecorder()
        with recorder.span('YOLO predict (opaque API)') as root:
            with trace_context(recorder, root):
                if instance.model.mode == 'fail':
                    with pytest.raises(RuntimeError, match='detector failed'):
                        instance.inference(torch.zeros((2, 3, 16, 16)))
                else:
                    output = instance.inference(torch.zeros((2, 3, 16, 16)))
                    assert output is not None
        trace = recorder.snapshot()
        forward, = [span for span in trace.spans if span.name == 'Detection model forward (host call)']
        assert (forward.forward_subsystem, forward.forward_operation) == ('detection', 'predict')
        assert (forward.inputs, forward.passes) == (2, 1)
        assert [(item.name, item.shape, item.layout, item.dtype, item.device)
                for item in forward.input_tensors] == [('images', (2, 3, 16, 16), 'NCHW', 'float32', 'cpu')]
        return trace, forward

    for mode, expected_outputs in (
        ('tensor', ['predictions']),
        ('structured', ['predictions', 'raw.boxes', 'raw.scores', 'raw.feats.0', 'raw.feats.1']),
        ('nested', ['predictions', 'raw.one2many.boxes', 'raw.one2many.scores', 'raw.one2many.feats',
                    'raw.one2one.boxes', 'raw.one2one.scores', 'raw.one2one.feats']),
    ):
        instance = predictor(mode)
        trace, forward = run(instance)
        assert forward.status == 'completed'
        assert [item.name for item in forward.output_tensors] == expected_outputs
        assert all(item.layout is None for item in forward.output_tensors)
        assert len(trace.spans) == 2 and instance.model.calls == 1

    instance = predictor('fail')
    trace, forward = run(instance)
    assert forward.status == 'failed' and forward.output_tensors is None
    assert len(trace.spans) == 2 and instance.model.calls == 1

    for mode in ('unsupported', 'object'):
        instance = predictor(mode)
        trace, forward = run(instance)
        assert forward.status == 'completed' and forward.output_tensors is None
        summary = summarize_tensor_workload(trace_node(trace))
        assert (summary.input_metadata_count, summary.output_metadata_count) == (1, 0)

    # A replacement predictor instance uses its own model; cached instrumentation does not leak.
    first, second = predictor('tensor'), predictor('tensor')
    run(first)
    run(second)
    assert first.model is not second.model and first.model.calls == second.model.calls == 1
