"""Structured, read-only views of recorded wall times and workload.

A tree is not an execution trace: nested/derived measurements have no recorded
start or end positions. Run All summaries and retained results are separate.
"""
from dataclasses import dataclass

from grid_geometry.recognition.inference_policy import INFERENCE_POLICIES

from ..recognition.trace import retained_traces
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

    def share(self, parent):
        """A percentage of a measured enclosing scope, not of an unrelated job."""
        if (parent is None or parent.duration_ms is None or parent.duration_ms <= 0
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


def _run_node(result, model_ids, work):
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
        _node('geometry', 'Geometry', 'Run All geometry stage across all grids. See Retained geometry for detailed timings.',
              run.geometry.duration_ms, status=run.geometry.status,
              inputs=work.inputs if work is not None else None, passes=work.passes if work is not None else None,
              details=_work_details(work) if work is not None else ()),
        _node('numeric', 'Numeric recognition', 'Recognize eligible numeric displays sequentially; failures remain included.',
              run.numeric.duration_ms, status=run.numeric.status, children=numeric,
              details=_details(Eligible_detections=run.numeric_eligible, Attempted=len(numeric),
                               Successful=sum(a.status == 'completed' for a in run.numeric_attempts),
                               Failed=sum(a.status != 'completed' for a in run.numeric_attempts))),
        _node('cells', 'Cell recognition', 'Run All recognizes one accepted grid. Detailed retained cell results can be replaced later.',
              run.cell.duration_ms, status=run.cell.status, inputs=run.cell_count,
              details=_details(Cell_slots=run.cell_count, Extraction_valid=run.cell_valid,
                               Input_size=_size(run.cell_input_size), Device=run.cell_device)),
        _remainder('other', run.total_ms, intervals, 'Other orchestration'),
    )
    metadata = _details(Screenshot=_size(run.screenshot_size), Model_load_IDs=run.model_ids,
                        Model_identity=('Current loaded IDs match' if tuple(model_ids) == run.model_ids else
                                        'Historical operation; loaded IDs differ') if model_ids is not None else None)
    for name, model_id, path, digest in zip(('Detection', 'Geometry', 'Cell', 'Numeric'),
                                            run.model_ids, run.model_paths, run.model_hashes):
        if model_id is not None:
            metadata += ((name + ' checkpoint', _text(path)), (name + ' SHA-256', _text(digest)))
    return _node(f'run:{id(run)}', 'Run All — pipeline', 'Historical worker computation, detection through final recognition. '
                 'Excludes capture, loading, scheduling and UI publication. Retained stages below are not necessarily from this job.',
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
    ('change_detection', 'Selected input comparison', 'Compare only requested uint8 pixels and validity with retained evidence.',
     'Extracted RGB cells and validity, session cache, explicit selection', 'Slots requiring encoder work'),
    ('input_preparation', 'Input preparation', 'Convert extracted cells to normalized channel-first model tensors. Includes reference-extractor device transfer.',
     'Extracted RGB cells and validity mask', 'Float model input tensors and validity mask'),
    ('forward', 'Forward', 'Execute the trained cell model. Board-context/adaptive models also receive offsets and validity. The duration record does not contain a pass count; see measured execution traces for actual calls.',
     'Prepared cell tensors (and board context where required)', 'Visible logits or surface/content logits'),
    ('decoding', 'Decoding', 'Convert logits to state predictions and probabilities, including factorized evidence when applicable. No extra model forward.',
     'Model logits', 'Predictions, probabilities and diagnostic evidence'),
    ('output_materialization', 'Output materialization', 'Copy and organize inference outputs into CPU-side board-aligned arrays. Excludes viewer rendering.',
     'Predictions, evidence and extracted images', 'Retained NumPy arrays'),
)


def _cell_node(index, cell):
    board = cell.board
    timing = getattr(board, 'timing', None)
    valid = getattr(board, 'extraction_valid', None)
    count = valid_count(getattr(valid, 'size', None))
    shape = getattr(getattr(board, 'cell_images', None), 'shape', ())
    size = (shape[-2], shape[-3]) if len(shape) >= 3 else None
    incremental = getattr(board, 'incremental_workload', None)
    encoded = count if incremental is None else incremental.encoded_slots
    physical = count if incremental is None else incremental.physical_encoder_inputs
    normalized = count if incremental is None else incremental.normalized_slots
    extracted = count if incremental is None else incremental.extracted_slots
    compared = 0 if incremental is None else incremental.compared_slots
    reused_predictions = incremental is not None and incremental.reused_cpu_predictions
    calls = None if incremental is None else incremental.encoder_calls
    workload = () if incremental is None else _details(
        Inference_mode='Targeted' if incremental.targeted else 'Full session initialization',
        Requested_slots=incremental.requested_slots, Extracted_slots=extracted, Compared_slots=compared,
        Changed_slots=incremental.changed_slots, Verified_unchanged_slots=incremental.verified_unchanged_slots,
        Unrequested_slots=incremental.unrequested_slots, Normalized_slots=normalized,
        Batch_policy=incremental.batch_policy, Selected_bucket=incremental.bucket_size or 'None',
        Logical_encoder_inputs=encoded,
        Physical_encoder_inputs=physical, Padded_encoder_inputs=incremental.padded_encoder_inputs,
        Batch_utilization=f'{incremental.batch_utilization:.2%}' if calls else 'N/A',
        Reused_encoder_slots=incremental.reused_slots, Encoder_calls=calls,
        Reused_CPU_predictions=reused_predictions,
        Context_slots=incremental.context_slots, Surface_classified_slots=incremental.surface_classified_slots,
        Content_classified_slots=incremental.content_classified_slots,
        Visible_classified_slots=incremental.visible_classified_slots)
    children = []
    if timing is not None:
        for key, label, description, inputs, outputs in _CELL_STAGES:
            if key == 'change_detection' and incremental is None:
                continue
            seconds = valid_ms(getattr(timing, key, None))
            is_forward = key == 'forward'
            skipped = ((key == 'extraction' and extracted == 0)
                       or (key == 'change_detection' and not compared)
                       or (key in ('input_preparation', 'forward') and encoded == 0)
                       or (key == 'decoding' and reused_predictions))
            measurement = 'Synchronized host wall time'
            if key == 'change_detection':
                measurement = 'Host wall time including change mask read' if compared else 'Host wall time'
            elif is_forward and incremental is not None:
                description = ('Inputs count physical encoder rows including padding. Only real cells enter '
                               'classification and board context. Passes count encoder calls.')
            elif key == 'input_preparation' and incremental is not None:
                description = 'Gather selected uint8 cell images, normalize them and prepare the complete validity mask.'
            elif key == 'output_materialization' and reused_predictions:
                description = 'Copy the CPU prediction snapshot and materialize complete retained cell evidence.'
            stage_inputs = {'extraction': extracted, 'change_detection': compared,
                            'input_preparation': normalized, 'forward': physical}.get(key)
            children.append(_node(key, label, description, None if seconds is None else seconds * 1000,
                                  inputs=stage_inputs, passes=calls if is_forward else None,
                                  status='skipped' if skipped else None,
                                  details=_details(Inputs=inputs, Outputs=outputs, Device=cell.execution_device,
                                                   Cell_slots=count, Model_input=_size(size)) + (workload if is_forward else ()),
                                  measurement=measurement))
        children.append(_remainder('other', cell.duration_ms, [n.duration_ms for n in children], 'Other cell work'))
    description = ('Retained cell recognition API wall time; may be a standalone job. '
                   'Extraction-valid cells are not a measure of accuracy. Accelerator stages explicitly synchronize. ')
    description += ('All slots enter the model.' if incremental is None else
                    'Only requested slots are extracted. Inputs count real cells encoded. Passes count encoder calls.')
    return _node(f'cell:{id(cell)}', f'Grid {index + 1} — cells', description,
                 cell.duration_ms, inputs=encoded, passes=calls, status='completed', children=children,
                 details=_details(Rows=getattr(board, 'rows', None), Columns=getattr(board, 'columns', None),
                                  Cell_slots=count, Extraction_valid=int(valid.sum()) if valid is not None else None,
                                  Model_input=_size(size), Device=cell.execution_device, Model_load_ID=cell.model_id,
                                  FiLM_surface_board_context=('Enabled' if cell.film_surface_context_enabled else 'Bypassed') if cell.film_surface_context_enabled is not None else None,
                                  Checkpoint=cell.checkpoint_path, SHA256=cell.checkpoint_sha256 or cell.fingerprint_status) + workload)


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
    'YOLO predict (opaque API)': 'One detector API call. Internal model-reported timings have no recorded timestamps; forward count is unavailable.',
    'Geometry API': 'Resolve the device, recognize all grid detections and assemble geometry results.',
    'Preliminary search': 'Find the working scale and initial local lattice.',
    'Initial preparation': 'Prepare selected observation canvases, transforms and known masks.',
    'Final inference and boundary search': 'Predict observations, reuse evidence and search directional boundaries.',
    'Global decoding': 'Estimate the shared lattice and validate candidate geometry.',
    'Compact predictor batch': 'Prepare one batch, run the model, project dense fields to compact evidence and copy the outputs to the host.',
    'Extraction': 'Extract requested cell slots from the original screenshot using continuous grid edges.',
    'Prepare native screenshot tensor': 'Copy RGB pixels and enqueue device transfer. Completion is included in Extraction.',
    'Input preparation': 'Prepare validity and arrange and normalize encoder inputs.',
    'Forward (synchronized)': 'Run or update the cell model and complete the existing device synchronization.',
    'Compare selected inputs': 'Compare requested uint8 images and validity. Unrequested slots retain prior evidence.',
    'Pad cell encoder inputs': 'Append duplicate input rows. Inputs count added rows. Host time is included in Forward.',
    'Cell encoder forward (host call)': 'One host invocation of the local encoder. Inputs include padding. Accelerator execution may continue after the call.',
    'Aggregate board context': 'Recompute context from all current extraction-valid cached embeddings.',
    'Classify board surfaces': 'Apply adaptive board-conditioned surface classification to all embeddings.',
    'Classify local content': 'Recompute content logits only for re-encoded cells.',
    'Classify board context': 'Classify both heads using all current embeddings and complete valid board context.',
    'Classify local surfaces and content': 'Recompute independent surface and content logits for re-encoded cells.',
    'Classify local visible states': 'Recompute independent visible logits for re-encoded cells.',
    'Decoding': 'Convert model logits to class predictions and probabilities.',
    'Output materialization': 'Materialize complete retained cell evidence and publish independently owned CPU output arrays.',
    'Materialize model predictions': 'Materialize newly decoded predictions and evidence as independent CPU arrays.',
    'Copy cached CPU predictions': 'Copy the retained CPU predictions and evidence into independently owned result arrays.',
    'Numeric inference API': 'Preprocess the crop, run the numeric network, decode CTC and materialize CPU outputs.',
    'CTC decoding': 'Collapse repeated symbols and blanks into the literal numeric display transcription.',
}


def _trace_node(trace, span, children_by_parent):
    description = _TRACE_DESCRIPTIONS.get(span.name, 'Recorded host wall-clock operation.')
    if span.name.endswith('(host call)') and span.name not in _TRACE_DESCRIPTIONS:
        description = ('One actual model invocation on the host. The accelerator may continue executing after this call returns; '
                       'this is not GPU kernel time.')
    children = tuple(_trace_node(trace, child, children_by_parent)
                     for child in children_by_parent.get(span.id, ()))
    details = _details(Start_offset=f'{trace.offset_ms(span):.3f} ms',
                       End_offset=f'{(span.end_ns - trace.root.start_ns) / 1e6:.3f} ms',
                       Thread=span.thread_name, Thread_ID=span.thread_id, Device=span.device,
                       Error_type=span.error_type)
    if span.logical_inputs is not None:
        details += _details(Logical_encoder_inputs=span.logical_inputs, Physical_encoder_inputs=span.inputs,
                            Padded_encoder_inputs=span.padded_inputs, Batch_policy=span.batch_policy,
                            Selected_bucket=span.bucket_size or 'None')
    return PerformanceNode(f'span:{span.id}', span.name, description, span.duration_ms,
                           span.inputs, span.passes, span.status, 'Measured host span (inclusive)',
                           details, children, trace.id, span.id)


def trace_nodes(traces):
    """Stable trace/span identities shared with the timeline."""
    nodes = []
    for trace in traces:
        children_by_parent = {}
        for span in trace.spans:
            children_by_parent.setdefault(span.parent_id, []).append(span)
        root = _trace_node(trace, trace.root, children_by_parent)
        nodes.append(PerformanceNode(f'trace:{trace.id}', root.label, root.description,
                                     root.duration_ms, root.inputs, root.passes, root.status,
                                     root.measurement, root.details, root.children, trace.id, trace.root.id))
    if not nodes:
        return None
    return _node('traces', 'Execution traces (measured)',
                 'Actual host timestamps, grouped by independent jobs. Nested workloads are not additive. '
                 'A completed span exited normally; child failures may still exist. Model-call counters count attempted '
                 'calls. Host overlap does not establish accelerator overlap.',
                 measurement='Grouping only', children=nodes)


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


def performance_nodes(result, cells=(), numerics=(), dense=None, current_model_ids=None, solvers=()):
    """Build independent measurement scopes from retained, eligible recognition data.

    `cells` and `numerics` contain eligible results supplied by RecognitionSelection;
    no current recognition selection or model execution is required here.
    """
    if result is None:
        return ()
    cells, numerics, solvers = tuple(cells), tuple(numerics), tuple(solvers)
    roots = []
    works = tuple(grid_workload(grid) for grid in result.grids)
    combined = combined_workload(works)
    if result.run_performance is not None:
        # Geometry reruns construct a new result without the old RunPerformance.
        work = combined if result.run_performance.geometry.status == 'completed' else None
        roots.append(_run_node(result, current_model_ids, work))
    if result.job_scope is not None or 'job wall ms' in result.timings:
        roots.append(_node(f'job:{id(result)}', 'Latest detection / geometry job',
                           'Recorded job wall time. Not the sum of currently retained stage results.',
                           result.timings.get('job wall ms'), details=_details(Scope=result.job_scope,
                                                                              Cell_outcome=result.job_cell_status)))
    children = []
    if not result.carried_geometry and (result.detection_provenance is not None or any(k.startswith('YOLO ') for k in result.timings)):
        children.append(_detection_node(result))
    if not result.carried_geometry and (result.grids or result.geometry_provenance is not None or 'geometry wall ms' in result.timings):
        children.append(_geometry_node(result, works, combined))
    if children:
        roots.append(_node(f'retained:{id(result)}', 'Retained detection / geometry', 'Current retained stage measurements; '
                           'may originate from different jobs. No combined duration is implied.', measurement='Grouping only', children=children))
    cell_nodes = [_cell_node(i, cell) for i, grid in enumerate(result.grids) for cell in cells
                  if cell.source_result is result and cell.grid is grid and not cell.carried_forward]
    if cell_nodes:
        roots.append(_node('cells', 'Retained cell results', 'Eligible cell results in snapshot geometry order. '
                           'Each can come from a different recognition job.', measurement='Grouping only', children=cell_nodes))
    if numerics:
        roots.append(_node('numerics', 'Retained numeric results', 'Eligible numeric results; may originate from separate jobs.',
                           measurement='Grouping only', children=[_numeric_node(value) for value in numerics]))
    if dense is not None:
        roots.append(_node(f'dense:{id(dense)}', 'Dense diagnostic re-inference', 'Separate diagnostic inference, not the original compact prediction.',
                           dense.duration_ms, inputs=1, passes=1, details=_details(Dense_host_output=_bytes(dense.payload_bytes))))
    solver_nodes = [_solver_node(i, solver) for i, grid in enumerate(result.grids) for solver in solvers
                    if solver.request.recognition.source_result is result and solver.request.recognition.grid is grid]
    if solver_nodes:
        roots.append(_node('solvers', 'Retained solver results', 'Eligible per-grid solver jobs; no combined duration is implied.',
                           measurement='Grouping only', children=solver_nodes))
    traces = trace_nodes(retained_traces(result, cells, numerics, dense, solvers))
    if traces is not None:
        roots.append(traces)
    return tuple(roots)
