"""Read-only performance report from retained recognition results.

Wall intervals nest; workload counters and arithmetic estimates are not timers.
No device operations, inference, or diagnostic recomputation occur here.
"""
from grid_geometry.recognition.inference_policy import INFERENCE_POLICIES

from .performance_data import (combined_workload, grid_workload, sum_known as _sum,
                               timing_remainder as _difference, valid_ms as _ms)


def _workload_lines(work, indent='  '):
    def number(value):
        return 'Unavailable' if value is None else f'{value:,}'

    def bytes_text(value):
        return 'Unavailable' if value is None else f'{value:,} B ({value / 1024:,.2f} KiB)'

    def ratio(numerator, denominator, multiplier, suffix):
        if numerator is None or denominator is None or denominator <= 0:
            return 'Unavailable'
        return f'{numerator / denominator * multiplier:,.2f}{suffix}'

    return [indent + text for text in (
        f'Actual model inputs: {number(work.inputs)}',
        f'Forward passes: {number(work.passes)}',
        f'Mean inputs / pass (derived): {ratio(work.inputs, work.passes, 1, "")}',
        f'Effective inputs / s (derived, predictor interval): {ratio(work.inputs, work.inference_ms, 1000, "")}',
        f'Preliminary model inputs: {number(work.preliminary_inputs)}',
        f'Final model inputs (excludes preliminary reuse): {number(work.final_inputs)}',
        f'Unique initial observations: {number(work.initial_unique)}',
        f'Unique retry observations: {number(work.retry_unique)}',
        f'Unpredicted final observations: {number(work.unpredicted)}',
        f'Retry prediction requests (includes preliminary reuse): {number(work.retry_prediction_requests)}',
        f'Exact preliminary prediction reuses: {number(work.preliminary_reuse)}',
        f'Observation cache hits (not necessarily avoided inference): {number(work.cache_hits)}',
        f'Compact host output (accounted): {bytes_text(work.payload)}',
        f'Dense float32 equivalent (derived, actual inputs): {bytes_text(work.dense_equivalent)}',
        f'Dense / compact payload ratio (derived): {ratio(work.dense_equivalent, work.payload, 1, "x")}',
    )]


def performance_report(result, grid=None, cell=None, dense=None, current_model_ids=None):
    """Format nested timing scopes without adding overlapping intervals."""
    if result is None:
        return ''
    lines = []

    def heading(label):
        if lines:
            lines.append('')
        lines.append(label)

    def timing(label, value, level=1):
        value = _ms(value)
        lines.append('  ' * level + label + ': ' + ('Unavailable' if value is None else f'{value:,.3f} ms'))
        return value

    def value(label, text, level=1):
        lines.append('  ' * level + f'{label}: {text}')

    run = result.run_performance
    if run is not None:
        heading('RUN ALL — PIPELINE COMPUTATION')
        timing('Pipeline wall (inclusive)', run.total_ms)
        value('Boundary', 'Worker pipeline execution, detection through final recognition; excludes capture, loading, scheduling and UI publication')
        if run.screenshot_size is not None:
            value('Screenshot', f'{run.screenshot_size[0]} × {run.screenshot_size[1]} px')
        intervals = []
        for name, stage in (('Detection', run.detection), ('Geometry', run.geometry),
                            ('Numeric recognition', run.numeric), ('Cell recognition', run.cell)):
            value(name + ' status', stage.status)
            if stage.duration_ms is not None:
                intervals.append(_ms(stage.duration_ms))
                timing(name + ' stage (inclusive)', stage.duration_ms)
        timing('Other orchestration (derived remainder)', _difference(_ms(run.total_ms), intervals))
        value('Model load IDs (detection, geometry, cell, numeric)', str(run.model_ids))
        if current_model_ids is not None and tuple(current_model_ids) != run.model_ids:
            value('Model identity', 'Historical operation; current loaded models differ')
        for name, model_id, path, digest in zip(('Detection', 'Geometry', 'Cell', 'Numeric'),
                                                run.model_ids, run.model_paths, run.model_hashes):
            if model_id is not None:
                value(name + ' model', f'load ID {model_id}; checkpoint {path or "Unavailable"}; SHA-256 {digest or "Unavailable"}')
        if result.detection_provenance is not None:
            value('Detection device', result.detection_provenance.resolved_device)
            value('Requested detection image size', str(result.detection_provenance.requested_image_size))
        if result.geometry_provenance is not None:
            value('Geometry device', result.geometry_provenance.resolved_device)
        if run.cell_device is not None:
            value('Cell device', run.cell_device)
        if run.cell_count is not None:
            value('Cells', f'{run.cell_count} slots; {run.cell_valid} extraction-valid')
        if run.cell_input_size is not None:
            value('Cell model input', f'{run.cell_input_size[0]} × {run.cell_input_size[1]} px per cell')
        if len(run.cell_attempts) > 1:
            value('Cell grids attempted', len(run.cell_attempts))
            for index, status, duration in run.cell_attempts:
                value(f'Grid {index + 1}', status)
                timing('Cell attempt wall', duration, 2)
        heading('RUN ALL — NUMERIC DISPLAYS')
        successful = sum(attempt.status == 'completed' for attempt in run.numeric_attempts)
        value('Eligible detections', run.numeric_eligible)
        value('Attempted', len(run.numeric_attempts))
        value('Successful', successful)
        value('Failed', len(run.numeric_attempts) - successful)
        for attempt in run.numeric_attempts:
            value(f'Detection index {attempt.detection_index} ({attempt.component})', attempt.status)
            timing('Attempt wall, including crop and inference', attempt.duration_ms, 2)
            if attempt.inference_ms is not None:
                timing('Numeric API wall (nested)', attempt.inference_ms, 3)
            if attempt.crop_size is not None:
                value('Crop', f'{attempt.crop_size[0]} × {attempt.crop_size[1]} px', 2)
            if attempt.input_size is not None:
                value('Model input', f'{attempt.input_size[0]} × {attempt.input_size[1]} px', 2)
            if attempt.execution_device is not None:
                value('Device', attempt.execution_device, 2)
            if attempt.error is not None:
                value('Failure', attempt.error, 2)
        lines.append('  Numeric API wall includes preprocessing, forward, CTC decoding and CPU output materialization; crop extraction is outside it.')
        lines.append('  On CUDA/MPS, successful numeric and geometry outputs are copied to CPU before their timers stop; cell stages explicitly synchronize.')
        lines.append('  Wall intervals may include previously queued device work; they are not GPU-only timings.')
        lines.append('  Failed attempts are wall intervals up to the exception and may not include completion of asynchronous device work.')

    if not result.carried_geometry:
        times = result.timings
        heading('LATEST DETECTION / GEOMETRY JOB')
        scope = {'all': 'Detection + optional geometry, numeric and cell stages', 'yolo': 'Detection only',
                 'geometry': 'Geometry only (detection retained)'}.get(result.job_scope, 'Not recorded')
        value('Scope', scope)
        if result.job_cell_status is not None:
            value('Cell outcome at job completion', result.job_cell_status)
        timing('Job wall (inclusive)', times.get('job wall ms'))
        lines.append('  Job wall is not the sum of the current stage results; stages may be run separately.')

        heading('DETECTION (retained stage)')
        timing('YOLO wall (inclusive)', times.get('YOLO wall ms'))
        for key, duration in times.items():
            if key.startswith('YOLO reported ') and key.endswith(' ms'):
                timing(key[len('YOLO reported '):-3] + ' (model-reported)', duration, 2)
        lines.append('  Model-reported times are nested, not extra wall time.')

        heading('GEOMETRY (retained stage)')
        geometry_wall = timing('Geometry wall (excludes model/device setup)', times.get('geometry wall ms'))
        if result.geometry_provenance is not None:
            value('Device', result.geometry_provenance.resolved_device)
            value('Batch limit', result.geometry_provenance.batch_size)
            value('Geometry inference method', INFERENCE_POLICIES[result.geometry_provenance.inference_policy])
        if result.grids:
            totals = [_ms(g.timings.get('total grid geometry ms')) for g in result.grids]
            timing('All grid totals (derived sum)', _sum(totals), 2)
            timing('Outside grid intervals (derived remainder)', _difference(geometry_wall, totals), 2)
            for g, total in zip(result.grids, totals):
                status = getattr(g.compact_result, 'status', 'unavailable')
                timing(f'Grid {g.detection_index + 1} ({status})', total, 2)
            workloads = [grid_workload(g) for g in result.grids]
            combined = combined_workload(workloads)
            heading('ALL GRIDS — WORKLOAD')
            timing('Predictor interval (derived sum, nested)', combined.inference_ms)
            lines.extend(_workload_lines(combined))

        if grid is not None and any(grid is g for g in result.grids):
            heading(f'SELECTED GRID {grid.detection_index + 1} — TIMINGS')
            t = grid.timings
            total = timing('Grid total (inclusive)', t.get('total grid geometry ms'))
            search_ms = timing('Preliminary search', t.get('preliminary search ms'), 2)
            compact = grid.compact_result
            if compact is not None and hasattr(compact, 'search'):
                trials = compact.search.trials
                inference = [_ms(trial.inference_ms) for trial in trials]
                fitting = [_ms(trial.recognition_ms) for trial in trials]
                timing('Trial predictor intervals (derived sum)', _sum(inference), 3)
                timing('Trial lattice fitting (derived sum)', _sum(fitting), 3)
                timing('Other preliminary work (derived remainder)', _difference(search_ms, inference + fitting), 3)
                for trial in trials:
                    value(f'Trial {trial.index} / scale {trial.scale:g}', 'selected' if trial is compact.search.selected_trial else 'not selected', 3)
                    timing('Predictor wall', trial.inference_ms, 4)
                    timing('Local lattice fit', trial.recognition_ms, 4)
            has_plan = compact is not None and getattr(compact, 'plan', None) is not None
            preparation = timing('Initial preparation' if has_plan else 'Initial preparation (not reached or unavailable)', t.get('initial preparation ms') if has_plan else None, 2)
            final_search = timing('Final inference and boundary search' if has_plan else 'Final search (not reached or unavailable)', t.get('final inference and search ms') if has_plan else None, 2)
            if has_plan:
                lines.append('      Includes retry preparation, reuse checks, peak extraction and movement; not separately timed.')
            has_global = compact is not None and getattr(compact, 'boundary_search', None) is not None
            global_ms = timing('Global decoding' if has_global else 'Global decoding (not reached or unavailable)', t.get('global decoding ms') if has_global else None, 2)
            sub = getattr(compact, 'decoding_timings_ms', None) or {}
            if has_global:
                lattice = timing('Lattice (inclusive)', sub.get('lattice'), 3)
                for key in ('signal_alignment', 'global_fft', 'global_coherence', 'local_fallback'):
                    if key in sub:
                        timing(key.replace('_', ' ').capitalize(), sub[key], 4)
                consensus = timing('Boundary consensus and candidate geometry', sub.get('boundary_consensus'), 3)
                validation = timing('Rectangle validation', sub.get('rectangle_validation'), 3)
                timing('Other global work (derived remainder)', _difference(global_ms, [lattice, consensus, validation]), 3)
            stages = [search_ms] + ([preparation, final_search] if has_plan else []) + ([global_ms] if has_global else [])
            if compact is not None and hasattr(compact, 'search'):
                timing('Outside recognition stages (derived remainder)', _difference(total, stages), 2)
            work = grid_workload(grid)
            timing('Predictor interval (overlaps search stages; not additive)', work.inference_ms)
            heading('SELECTED GRID — WORKLOAD')
            if hasattr(compact, 'inference_policy'):
                value('Geometry inference method', INFERENCE_POLICIES[compact.inference_policy])
            lines.extend(_workload_lines(work))

    if cell is not None and cell.source_result is result and not cell.carried_forward:
        heading('CURRENT CELL RESULT (may be a separate job)')
        value('Grid', cell.grid.detection_index + 1)
        if cell.film_surface_context_enabled is not None:
            value('FiLM surface board context', 'Enabled' if cell.film_surface_context_enabled else 'Bypassed')
        total = timing('Cell wall (inclusive)', cell.duration_ms)
        work = getattr(cell.board, 'incremental_workload', None)
        if work is not None:
            value('Inference mode', 'Targeted' if work.targeted else 'Full session initialization')
            value('Total slots', work.total_slots)
            value('Requested slots', work.requested_slots)
            value('Extracted slots', work.extracted_slots)
            value('Compared slots', work.compared_slots)
            value('Changed requested slots', work.changed_slots if work.targeted else 'N/A')
            value('Verified unchanged slots', work.verified_unchanged_slots)
            value('Unrequested slots', work.unrequested_slots)
            value('Normalized inputs', work.normalized_slots)
            value('Batch policy', work.batch_policy)
            value('Selected bucket', work.bucket_size or 'None')
            value('Logical encoder inputs', work.encoded_slots)
            value('Physical encoder inputs', work.physical_encoder_inputs)
            value('Padded encoder inputs', work.padded_encoder_inputs)
            value('Batch utilization', f'{work.batch_utilization:.2%}' if work.encoder_calls else 'N/A')
            value('Encoder calls', work.encoder_calls)
            value('Reused embeddings', work.reused_slots)
            value('Context slots', work.context_slots)
            value('Surface classified slots', work.surface_classified_slots)
            value('Content classified slots', work.content_classified_slots)
            value('Visible classified slots', work.visible_classified_slots)
            value('Prediction materialization', 'Cached CPU copies' if work.reused_cpu_predictions else 'Fresh model outputs')
        board_timing = getattr(cell.board, 'timing', None)
        if board_timing is not None:
            stages = []
            keys = ['extraction', 'input_preparation', 'forward', 'decoding', 'output_materialization']
            if work is not None:
                keys.insert(1, 'change_detection')
            for key in keys:
                seconds = _ms(getattr(board_timing, key, None))
                label = 'Selected input comparison' if key == 'change_detection' else key.replace('_', ' ').capitalize()
                if work is not None and ((key == 'change_detection' and not work.compared_slots)
                                         or (key == 'extraction' and not work.extracted_slots)
                                         or (key in ('input_preparation', 'forward', 'decoding') and not work.encoded_slots)):
                    label += ' (skipped)'
                stages.append(timing(label, None if seconds is None else seconds * 1000, 2))
            timing('Other cell work (derived remainder)', _difference(total, stages), 2)
    if dense is not None:
        heading('DENSE DIAGNOSTIC RE-INFERENCE (separate)')
        timing('Diagnostic wall', dense.duration_ms)
        value('Forward passes', 1)
        value('Dense host output', f'{dense.payload_bytes:,} B')
    heading('ACCOUNTING NOTES')
    lines.extend([
        '  Wall timings are retained measurements, not GPU kernel profiles.',
        '  Predictor interval includes input preparation, inference, projection and host output materialization.',
        '  Derived remainders exclude only the listed non-overlapping child intervals.',
        '  Unavailable values are not treated as zero. Host payload is not measured bus traffic.',
        '  Diagnostic inspection and rendering are not included in recognition latency.',
        '  Phase/FFT and boundary panel computations are not separately timed.',
    ])
    return '\n'.join(lines)
