"""Measured operation trees and supplemental Inspector measurements."""
from dataclasses import dataclass

from grid_geometry.recognition.inference_policy import INFERENCE_POLICIES

from ..recognition.results import RunPerformance
from ..recognition.trace import TensorMetadata
from .performance_data import combined_workload, grid_workload, timing_remainder, valid_count, valid_ms


@dataclass(frozen=True)
class PerformanceNode:
    key: str
    label: str
    description: str
    duration_ms: float | None = None
    inputs: int | None = None
    passes: int | None = None
    status: str | None = None
    measurement: str = 'Inclusive host wall time'
    details: tuple[tuple[str, str], ...] = ()
    children: tuple['PerformanceNode', ...] = ()
    trace_id: str | None = None
    span_id: int | None = None
    measurements: tuple['PerformanceNode', ...] = ()
    execution_id: str | int | None = None
    session_execution_id: str | None = None

    share_enabled: bool = True
    input_tensors: tuple[TensorMetadata, ...] | None = None
    output_tensors: tuple[TensorMetadata, ...] | None = None
    forward_subsystem: str | None = None
    forward_operation: str | None = None

    def share(self, parent):
        """A percentage of a measured enclosing scope, not of an unrelated job."""
        if (not self.share_enabled or parent is None or not parent.share_enabled or parent.duration_ms is None or parent.duration_ms <= 0
                or self.duration_ms is None or self.duration_ms > parent.duration_ms):
            return None
        return 100 * self.duration_ms / parent.duration_ms


def _text(value):
    return 'Unavailable' if value is None else str(value)


def _size(value):
    return None if value is None else f'{value[0]} × {value[1]} px'


def _details(**values):
    return tuple((key.replace('_', ' '), _text(value)) for key, value in values.items())


def _node(key, label, description, duration=None, *, inputs=None, passes=None,
          status=None, measurement='Inclusive host wall time', details=(), children=()):
    return PerformanceNode(key, label, description, valid_ms(duration), valid_count(inputs), valid_count(passes),
                           status, measurement, tuple(details), tuple(children))


def _remainder(key, parent, children, label='Other work'):
    return _node(key, label, 'Arithmetic remainder after subtracting the listed non-overlapping child intervals. '
                 'Not an independently timed operation or a timeline event.',
                 timing_remainder(valid_ms(parent), [valid_ms(value) for value in children]), measurement='Derived remainder')


def _ratio(n, d, multiplier=1, suffix=''):
    return 'Unavailable' if n is None or d is None or d <= 0 else f'{n / d * multiplier:,.2f}{suffix}'


def _bytes(value):
    return None if value is None else f'{value:,} B ({value / 1024:,.2f} KiB)'


def _work_details(work):
    return _details(Actual_model_inputs=work.inputs, Forward_passes=work.passes,
                    Mean_inputs_per_pass=_ratio(work.inputs, work.passes),
                    Effective_inputs_per_second=_ratio(work.inputs, work.inference_ms, 1000),
                    Preliminary_model_inputs=work.preliminary_inputs, Final_model_inputs=work.final_inputs,
                    Unique_initial_observations=work.initial_unique, Unique_retry_observations=work.retry_unique,
                    Unpredicted_final_observations=work.unpredicted,
                    Retry_prediction_requests=work.retry_prediction_requests,
                    Exact_preliminary_prediction_reuses=work.preliminary_reuse,
                    Observation_cache_hits=work.cache_hits, Compact_host_output=_bytes(work.payload),
                    Dense_float32_equivalent=_bytes(work.dense_equivalent),
                    Dense_to_compact_ratio=_ratio(work.dense_equivalent, work.payload, suffix='×'))


def _provenance(value):
    if value is None:
        return ()
    return _details(Device=value.resolved_device, Requested_device=value.requested_device,
                    Model_load_ID=value.model_id, Checkpoint=value.checkpoint_path,
                    SHA256=value.checkpoint_sha256 or value.fingerprint_status)


def _run_node(result, work):
    run = result.run_performance
    numeric = []
    for i, attempt in enumerate(run.numeric_attempts):
        children = ()
        if attempt.inference_ms is not None:
            children = (_node('api', 'Numeric API', 'Preprocess the crop, run the model, decode CTC and '
                              'materialize CPU outputs. Excludes the source crop extraction.', attempt.inference_ms),)
        numeric.append(_node(str(i), f'{attempt.component} (detection {attempt.detection_index + 1})',
                             'One attempted numeric display recognition, including crop extraction.',
                             attempt.duration_ms, status=attempt.status, children=children,
                             details=_details(Crop=_size(attempt.crop_size), Model_input=_size(attempt.input_size),
                                              Device=attempt.execution_device, Failure=attempt.error)))
    # Only subtract known executed intervals. Skipped stages have no interval;
    # a missing duration for an executed stage is not zero.
    stages = (run.detection, run.geometry, run.numeric, run.cell)
    intervals = [s.duration_ms for s in stages if not s.status.startswith('skipped') or s.duration_ms is not None]
    children = (
        _node('detection', 'Detection', 'Run All detection stage, including model wrapper overhead.',
              run.detection.duration_ms, status=run.detection.status),
        _node('geometry', 'Geometry', 'Run All geometry stage across all grids.',
              run.geometry.duration_ms, status=run.geometry.status,
              inputs=work.inputs if work is not None else None, passes=work.passes if work is not None else None,
              details=_work_details(work) if work is not None else ()),
        _node('numeric', 'Numeric recognition', 'Recognize eligible numeric displays sequentially; failures remain included.',
              run.numeric.duration_ms, status=run.numeric.status, children=numeric,
              details=_details(Eligible_detections=run.numeric_eligible, Attempted=len(numeric),
                               Successful=sum(a.status == 'completed' for a in run.numeric_attempts),
                               Failed=sum(a.status != 'completed' for a in run.numeric_attempts))),
        _node('cells', 'Cell recognition', 'Run All cell recognition across accepted grids.',
              run.cell.duration_ms, status=run.cell.status, inputs=run.cell_count,
              details=_details(Cell_slots=run.cell_count, Extraction_valid=run.cell_valid,
                               Input_size=_size(run.cell_input_size), Device=run.cell_device)),
        _remainder('other', run.total_ms, intervals, 'Other orchestration'),
    )
    metadata = _details(Screenshot=_size(run.screenshot_size), Model_load_IDs=run.model_ids)
    for name, model_id, path, digest in zip(('Detection', 'Geometry', 'Cell', 'Numeric'),
                                            run.model_ids, run.model_paths, run.model_hashes):
        if model_id is not None:
            metadata += ((name + ' checkpoint', _text(path)), (name + ' SHA-256', _text(digest)))
    return _node(f'run:{id(run)}', 'Run All — pipeline', 'Worker computation from detection through final recognition. '
                 'Excludes capture, loading, scheduling and UI publication.',
                 run.total_ms, details=metadata, children=children)


_YOLO_DESCRIPTIONS = {
    'preprocess': 'Prepare the screenshot as the detector input, including resizing/letterboxing, tensor conversion and device preparation.',
    'inference': 'Execute the detector model on the prepared input.',
    'postprocess': 'Convert model outputs into detections, including filtering and coordinate conversion performed by the detector.',
}


def _detection_node(result):
    times = result.timings
    total = times.get('YOLO wall ms')
    children = []
    for key, value in times.items():
        if key.startswith('YOLO reported ') and key.endswith(' ms'):
            name = key[len('YOLO reported '):-3]
            children.append(_node(name, name.capitalize(), _YOLO_DESCRIPTIONS.get(name, 'Duration reported by the detector.'),
                                  value, measurement='Model-reported duration (nested)'))
    if children:
        children.append(_remainder('other', total, [n.duration_ms for n in children], 'Unattributed wall time'))
    prov = result.detection_provenance
    details = _provenance(prov) + _details(Detections=len(result.detections))
    if prov is not None:
        details += _details(Requested_image_size=prov.requested_image_size, Confidence=prov.confidence,
                            Effective_image_size=_size(prov.effective_image_size))
    return _node('detection', 'Detection', 'Retained YOLO call wall time. Model-reported child durations are nested, '
                 'not additional time; individual start/end timestamps and forward counts are not recorded.',
                 total, details=details, children=children)


_LATTICE_DESCRIPTIONS = {
    'signal_alignment': 'Align local lattice signals in shared screenshot coordinates.',
    'global_fft': 'Estimate periodic lattice structure from aligned evidence using the FFT.',
    'global_coherence': 'Evaluate the consistency of the global lattice estimate.',
    'local_fallback': 'Use the existing local lattice fallback when the global estimate is unsuitable.',
}


def _grid_node(index, grid, work):
    t = grid.timings
    compact = grid.compact_result
    search = getattr(compact, 'search', None)
    plan = getattr(compact, 'plan', None)
    boundary_search = getattr(compact, 'boundary_search', None)
    total = t.get('total grid geometry ms')
    preliminary = t.get('preliminary search ms')
    trials = []
    for trial in getattr(search, 'trials', ()):
        predictor = _node('predictor', 'Compact predictor', 'Prepare the model input, infer dense fields, project to compact evidence '
                          'and materialize host output. This is not pure neural-network forward time.', trial.inference_ms, inputs=1)
        fitting = _node('fit', 'Local lattice fitting', 'Estimate a local lattice from the preliminary compact evidence.', trial.recognition_ms)
        trials.append(_node(str(trial.index), f'Trial {trial.index} / scale {trial.scale:g}',
                            'One preliminary scale trial. No complete trial wall interval is recorded.',
                            inputs=1, status='selected' if trial is search.selected_trial else 'not selected',
                            measurement='Grouping only', children=(predictor, fitting)))
    preliminary_children = list(trials)
    if search is not None:
        preliminary_children.append(_remainder('other', preliminary,
                                    [n.duration_ms for trial in trials for n in trial.children], 'Other preliminary work'))
    prep = t.get('initial preparation ms') if plan is not None else None
    final = t.get('final inference and search ms') if plan is not None else None
    decoding = t.get('global decoding ms') if boundary_search is not None else None
    sub = getattr(compact, 'decoding_timings_ms', None) or {}
    decoding_children = []
    if boundary_search is not None:
        lattice_children = [_node(k, k.replace('_', ' ').capitalize(), desc, sub[k])
                            for k, desc in _LATTICE_DESCRIPTIONS.items() if k in sub]
        decoding_children = [
            _node('lattice', 'Lattice', 'Estimate the shared grid lattice from compact local evidence.', sub.get('lattice'), children=lattice_children),
            _node('consensus', 'Boundary consensus and candidate geometry', 'Combine directional boundary measurements and construct the candidate rectangle.', sub.get('boundary_consensus')),
            _node('validation', 'Rectangle validation', 'Check the candidate geometry against the recognizer acceptance criteria.', sub.get('rectangle_validation')),
            _remainder('other', decoding, [sub.get(k) for k in ('lattice', 'boundary_consensus', 'rectangle_validation')], 'Other global work'),
        ]
    children = [
        _node('preliminary', 'Preliminary search', 'Find a suitable scale and local lattice by testing preliminary observations.',
              preliminary, inputs=work.preliminary_inputs, children=preliminary_children),
        _node('preparation', 'Initial preparation', 'Prepare selected full or sparse observation canvases, transforms and known masks.',
              prep, status=None if plan is not None else 'not reached or unavailable', details=_details(Unique_initial_observations=work.initial_unique)),
        _node('final', 'Final inference and boundary search', 'Predict initial and retry observations, reuse matching evidence, extract peaks '
              'and move directional boundary groups. These operations are not timed separately.', final, inputs=work.final_inputs,
              status=None if plan is not None else 'not reached or unavailable', details=_work_details(work)),
        _node('decoding', 'Global decoding', 'Combine the retained lattice and boundary evidence into validated grid geometry.', decoding,
              status=None if boundary_search is not None else 'not reached or unavailable', children=decoding_children),
    ]
    if search is not None:
        children.append(_remainder('other', total, [preliminary] + ([prep, final] if plan is not None else []) +
                                   ([decoding] if boundary_search is not None else []), 'Outside recognition stages'))
    # This aggregate overlaps two siblings; present it explicitly, never as a remainder child.
    children.append(_node('predictor', 'Predictor interval (overlapping)', 'Sum of predictor wall intervals across preliminary and final search. '
                          'Already included in the search stages; not additive. Includes preparation, inference, projection and host output.',
                          work.inference_ms, inputs=work.inputs, passes=work.passes, measurement='Overlapping aggregate', details=_work_details(work)))
    policy = getattr(compact, 'inference_policy', None)
    return _node(str(index), f'Grid {index + 1} (detection {grid.detection_index + 1})',
                 'One retained geometry result, including rejected candidates and unresolved search.', total,
                 inputs=work.inputs, passes=work.passes, status=getattr(compact, 'status', None),
                 details=_details(Inference_method=INFERENCE_POLICIES.get(policy), Detection_index=grid.detection_index) + _work_details(work), children=children)


def _geometry_node(result, works, combined):
    total = result.timings.get('geometry wall ms')
    children = [_grid_node(i, grid, work) for i, (grid, work) in enumerate(zip(result.grids, works))]
    details = _provenance(result.geometry_provenance)
    prov = result.geometry_provenance
    if prov is not None:
        details += _details(Inference_method=INFERENCE_POLICIES.get(prov.inference_policy), Batch_limit=prov.batch_size,
                            Initial_search_padding=prov.padding)
    if combined is not None:
        details += _details(Predictor_interval_ms=combined.inference_ms) + _work_details(combined)
        children.append(_remainder('other', total, [n.duration_ms for n in children], 'Outside grid intervals'))
    return _node('geometry', 'Geometry', 'Retained geometry stage across all grids; excludes model/device setup. '
                 'Predictor workload counts actual inputs and passes, not observations or cache hits.', total,
                 inputs=combined.inputs if combined else None, passes=combined.passes if combined else None,
                 details=details, children=children)


_CELL_STAGES = (
    ('extraction', 'Extraction', 'Extract individual RGB cell images using continuous grid edges. The Torch extractor includes native image transfer.',
     'Native screenshot, grid edges', 'Cell images, source rectangles, extraction-valid mask'),
    ('input_preparation', 'Input preparation', 'Convert extracted cells to normalized channel-first model tensors. Includes reference-extractor device transfer.',
     'Extracted RGB cells and validity mask', 'Float model input tensors and validity mask'),
    ('forward', 'Forward', 'Execute the trained cell model. Board-context/adaptive models also receive offsets and validity. Forward calls come from the execution trace when available.',
     'Prepared cell tensors (and board context where required)', 'Visible logits or surface/content logits'),
    ('decoding', 'Decoding', 'Convert logits to state predictions and probabilities, including factorized evidence when applicable. No extra model forward.',
     'Model logits', 'Predictions, probabilities and diagnostic evidence'),
    ('output_materialization', 'Output materialization', 'Copy and organize inference outputs into CPU-side board-aligned arrays. Excludes viewer rendering.',
     'Predictions, evidence and extracted images', 'Retained NumPy arrays'),
)


def _cell_spans(trace, root_id):
    if trace is None or root_id is None:
        return ()
    # Recorder snapshots are in span ID order, with parents preceding children.
    scope = {root_id}
    spans = []
    for span in trace.spans:
        if span.parent_id in scope:
            scope.add(span.id)
            spans.append(span)
    return tuple(spans)


def _cell_node(index, cell, spans=()):
    board = cell.board
    timing = getattr(board, 'timing', None)
    valid = getattr(board, 'extraction_valid', None)
    count = valid_count(getattr(valid, 'size', None))
    shape = getattr(getattr(board, 'cell_images', None), 'shape', ())
    size = (shape[-2], shape[-3]) if len(shape) >= 3 else None
    if cell.execution_trace is not None:
        spans = cell.execution_trace.spans
    forwards = tuple(span for span in spans if span.name == 'Cell model forward (host call)')

    def measured_total(samples, field):
        values = tuple(getattr(span, field) for span in samples)
        return sum(values) if values and all(value is not None for value in values) else None

    passes = measured_total(forwards, 'passes')
    model_inputs = measured_total(forwards, 'inputs') if forwards else count
    extraction = tuple(span for span in spans if span.name == 'Extraction')
    extracted = measured_total(extraction, 'inputs') if extraction else count
    children = []
    if timing is not None:
        for key, label, description, inputs, outputs in _CELL_STAGES:
            seconds = valid_ms(getattr(timing, key, None))
            is_forward = key == 'forward'
            stage_inputs = {'extraction': extracted, 'input_preparation': count, 'forward': model_inputs}.get(key)
            children.append(_node(key, label, description, None if seconds is None else seconds * 1000,
                                  inputs=stage_inputs, passes=passes if is_forward else None,
                                  details=_details(Inputs=inputs, Outputs=outputs, Device=cell.execution_device,
                                                   Cell_slots=count, Model_input=_size(size)),
                                  measurement='Synchronized host wall time'))
        children.append(_remainder('other', cell.duration_ms, [n.duration_ms for n in children], 'Other cell work'))
    description = ('Retained cell recognition API wall time; may be a standalone job. '
                   'Extraction-valid cells are not a measure of accuracy. Accelerator stages explicitly synchronize.')
    return _node(f'cell:{id(cell)}', f'Grid {index + 1} — cells', description,
                 cell.duration_ms, inputs=model_inputs, passes=passes, status='completed', children=children,
                 details=_details(Rows=getattr(board, 'rows', None), Columns=getattr(board, 'columns', None),
                                  Cell_slots=count, Extraction_valid=int(valid.sum()) if valid is not None else None,
                                  Model_input=_size(size), Device=cell.execution_device, Model_load_ID=cell.model_id,
                                  FiLM_surface_board_context=('Enabled' if cell.film_surface_context_enabled else 'Bypassed') if cell.film_surface_context_enabled is not None else None,
                                  Checkpoint=cell.checkpoint_path, SHA256=cell.checkpoint_sha256 or cell.fingerprint_status))


def _numeric_node(value):
    return _node(f'numeric:{id(value)}', f'{value.detection.name} (detection {value.detection_index + 1})',
                 'Retained numeric API wall time. Includes preprocessing, model execution, CTC decoding and CPU output '
                 'materialization; excludes source crop extraction. May be a standalone job. The duration record does not contain a pass count; see measured execution traces.', value.duration_ms,
                 inputs=1, status='completed', details=_details(Crop=_size(value.inference.original_size),
                 Model_input=_size(value.inference.input_size), Device=value.execution_device, Model_load_ID=value.model_id,
                 Checkpoint=value.checkpoint_path, SHA256=value.checkpoint_sha256 or value.fingerprint_status))


_TRACE_DESCRIPTIONS = {
    'Run All': 'One pipeline API invocation, including validation and result assembly. Not the narrower existing pipeline computation timer.',
    'Detection API': 'Run the detector and materialize detection results.',
    'YOLO predict (opaque API)': 'One detector API call. Internal model-reported timings have no recorded timestamps; the measured model forward is recorded separately when available.',
    'Detection model forward (host call)': 'One actual detector model invocation on the prepared input tensor, before detection postprocessing.',
    'Geometry API': 'Resolve the device, recognize all grid detections and assemble geometry results.',
    'Preliminary search': 'Find the working scale and initial local lattice.',
    'Initial preparation': 'Prepare selected observation canvases, transforms and known masks.',
    'Final inference and boundary search': 'Predict observations, reuse evidence and search directional boundaries.',
    'Global decoding': 'Estimate the shared lattice and validate candidate geometry.',
    'Compact predictor batch': 'Prepare one batch, run the model, project dense fields to compact evidence and copy the outputs to the host.',
    'Extraction': 'Extract all cell slots from the original screenshot using continuous grid edges.',
    'Prepare native screenshot tensor': 'Copy RGB pixels and enqueue device transfer. Completion is included in Extraction.',
    'Input preparation': 'Prepare validity and arrange and normalize encoder inputs.',
    'Forward (synchronized)': 'Run the full-board cell model and complete the existing device synchronization.',
    'Decoding': 'Convert model logits to class predictions and probabilities.',
    'Output materialization': 'Materialize complete retained cell evidence and publish independently owned CPU output arrays.',
    'Numeric inference API': 'Preprocess the crop, run the numeric network, decode CTC and materialize CPU outputs.',
    'CTC decoding': 'Collapse repeated symbols and blanks into the literal numeric display transcription.',
    'MSS initialization': 'Construct the MSS capture instance.',
    'MSS grab': 'Capture the requested rectangle from the MSS backend.',
    'MSS RGB conversion': 'Copy captured MSS BGRA pixels into owned RGB storage.',
    'MSS closure': 'Close the MSS capture instance and release its backend resources.',
    'Qt screen grab': 'Capture the requested rectangle from the Qt screen backend.',
    'Qt RGB conversion': 'Convert the captured pixmap to RGBA8888 and copy pixels into owned RGB storage.',
}


def _trace_node(trace, span, children_by_parent, measurements):
    description = _TRACE_DESCRIPTIONS.get(span.name, 'Recorded host wall-clock operation.')
    if span.name.endswith('(host call)') and span.name not in _TRACE_DESCRIPTIONS:
        description = ('One actual model invocation on the host. The accelerator may continue executing after this call returns; '
                       'this is not GPU kernel time.')
    children = tuple(_trace_node(trace, child, children_by_parent, measurements)
                     for child in children_by_parent.get(span.id, ()))
    details = _details(Start_offset=f'{trace.offset_ms(span):.3f} ms',
                       End_offset=f'{(span.end_ns - trace.root.start_ns) / 1e6:.3f} ms',
                       Thread=span.thread_name, Thread_ID=span.thread_id, Device=span.device,
                       Error_type=span.error_type)
    return PerformanceNode(f'span:{span.id}', span.name, description, span.duration_ms,
                           span.inputs, span.passes, span.status, 'Measured host span (inclusive)',
                           details, children, trace.id, span.id, measurements.get(span.id, ()),
                           input_tensors=span.input_tensors, output_tensors=span.output_tensors,
                           forward_subsystem=span.forward_subsystem,
                           forward_operation=span.forward_operation)


def trace_node(trace, measurements=None):
    children_by_parent = {}
    for span in trace.spans:
        children_by_parent.setdefault(span.parent_id, []).append(span)
    return _trace_node(trace, trace.root, children_by_parent, measurements or {})


def acquisition_details(trace):
    root = trace.root
    elapsed = root.end_ns - root.start_ns
    intervals = {span.name: span for span in trace.spans if span.parent_id == root.id}
    details = []
    excluded = []
    for name, label in (('Select region', 'region selection'), ('Scheduled wait', 'scheduled waiting')):
        if (span := intervals.get(name)) is not None:
            duration = span.end_ns - span.start_ns
            details.append((f'Recorded {label}', f'{duration / 1e6:,.3f} ms'))
            details.append((f'Elapsed excluding {label}', f'{(elapsed - duration) / 1e6:,.3f} ms'))
            excluded.append(duration)
    if len(excluded) == 2:
        # Region selection finishes before the scheduled wait starts.
        details.append(('Elapsed excluding region selection and scheduled waiting',
                        f'{(elapsed - sum(excluded)) / 1e6:,.3f} ms'))
    return tuple(details)


def _solver_node(index, solver):
    analysis = solver.analysis
    request = solver.request
    board = request.recognition.board
    mode = getattr(request.settings.mode, 'value', request.settings.mode)
    components = [
        _node(f'deduction:{i}', f'CSP component {i + 1}',
              'Independent component deduction; node budget applies to this component.',
              status=work.status.value, measurement='Workload only',
              details=_details(Variables=len(work.variables), Coordinates=work.variables, Nodes=work.nodes, Search_calls=work.search_calls))
        for i, work in enumerate(analysis.components)
    ]
    components += [
        _node(f'counting:{i}', f'Model counting component {i + 1}',
              'Independent component model enumeration; incomplete counts are not exact.',
              status=work.status.value, measurement='Workload only',
              details=_details(Variables=len(work.variables), Coordinates=work.variables, Nodes=work.nodes, Search_calls=1))
        for i, work in enumerate(analysis.counting)
    ]
    return _node(f'solver:{id(solver)}', f'Grid {index + 1} solver analysis',
                 'One retained solver job. Execution completed independently of the analysis outcome; '
                 'this duration is not added to recognition or other solver jobs.',
                 solver.duration_ms, status=analysis.status.value,
                 details=_details(Requested_mode=mode, Actual_method=analysis.method.value,
                                  Completion=analysis.status.value, Consistency=analysis.consistency.value,
                                  Rows=board.rows, Columns=board.columns, Cell_slots=board.rows * board.columns,
                                  Revealed_cells=board.rows * board.columns - len(analysis.safe) - len(analysis.mines) - len(analysis.unresolved),
                                  Safe_cells=len(analysis.safe), Mine_cells=len(analysis.mines),
                                  Unresolved_cells=len(analysis.unresolved), Search_nodes=analysis.nodes,
                                  Search_calls=analysis.search_calls, Node_budget_per_component=request.settings.node_budget,
                                  Total_mines=request.settings.total_mines,
                                  CSP_components=len(analysis.components), Counted_components=len(analysis.counting)),
                 children=components)


def execution_measurements(kind, value):
    """Snapshot inspector measurements while all of an execution's outputs are available."""
    if kind in ('all', 'yolo', 'geometry'):
        result = value.result if kind == 'all' else value
        works = tuple(grid_workload(grid) for grid in result.grids)
        combined = combined_workload(works)
        if 'job wall ms' in result.timings:
            yield None, _node('job', 'Worker computation', 'Recorded worker computation wall time.',
                              result.timings['job wall ms'])
        if kind == 'all' and isinstance(result.run_performance, RunPerformance):
            yield None, _run_node(result, combined if result.run_performance.geometry.status == 'completed' else None)
        if kind in ('all', 'yolo'):
            yield ('yolo', None), _detection_node(result)
        if kind == 'geometry' or (kind == 'all' and result.geometry_provenance is not None):
            yield ('geometry', None), _geometry_node(result, works, combined)
        if kind == 'all':
            for index, cell in value.cell_results.items():
                spans = _cell_spans(result.execution_trace, value.operation_spans.get(('cell', index)))
                yield ('cell', index), _cell_node(index, cell, spans)
            for index, numeric in value.numeric_results.items():
                yield ('numeric', index), _numeric_node(numeric)
    elif kind == 'cell':
        yield None, _cell_node(value.grid.detection_index, value)
    elif kind == 'numeric':
        yield None, _numeric_node(value)
    elif kind == 'solver':
        yield None, _solver_node(value.request.identity.index, value)
