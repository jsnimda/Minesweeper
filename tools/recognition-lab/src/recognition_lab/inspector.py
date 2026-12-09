"""Read-only property presentation over the authoritative recognition snapshot."""
from dataclasses import dataclass
from numbers import Number
import re

from .recognition_state import hypothesis_validation
from .viewer_selection import observation_source_bounds


@dataclass(frozen=True)
class Property:
    name: str
    value: str


@dataclass(frozen=True)
class Section:
    title: str
    properties: tuple[Property, ...]


def _value(value):
    if value is None:
        return 'Unavailable'
    if isinstance(value, bool):
        return 'Yes' if value else 'No'
    if isinstance(value, Number):
        # numpy scalar .item() retains its actual stored value, including float32.
        return repr(value.item() if hasattr(value, 'item') else value)
    if isinstance(value, str):
        return value if value else '(empty)'
    if isinstance(value, (tuple, list)) and len(value) <= 8 and all(
            v is None or isinstance(v, (str, Number, bool)) for v in value):
        return ', '.join(_value(v) for v in value) if value else '(empty)'
    return 'Unavailable'


def _section(title, pairs):
    return Section(title, tuple(Property(name, _value(value)) for name, value in pairs))


def _adaptive_value(value):
    """Format adaptive measurements for display without changing stored data."""
    if isinstance(value, Number) and not isinstance(value, bool):
        if isinstance(value, int) or getattr(value, 'dtype', None) and value.dtype.kind in 'iu':
            return str(value)
        return format(float(value), '.6g')
    if isinstance(value, (tuple, list)):
        return ', '.join(_adaptive_value(v) for v in value) if value else 'Not applicable'
    return _value(value)


def _adaptive_section(title, pairs):
    return Section(title, tuple(Property(name, _adaptive_value(value)) for name, value in pairs))


def _adaptive_sections(grid, detection=None):
    adaptive = grid.phase_data['adaptive']
    search = adaptive.search
    plan = adaptive.plan
    preliminary_success = search.termination == 'accepted'
    validation = adaptive.global_result
    status = {'search_unresolved': 'Preliminary search unresolved',
              'no_final_lattice': 'Final lattice unavailable',
              'rejected': 'Final candidate rejected', 'accepted': 'Complete board accepted'}.get(adaptive.status, adaptive.status)
    lattice = search.lattice
    sections = [
        _adaptive_section('Recognition summary', [
            ('Geometry mode', 'Adaptive'), ('Global strategy', grid.diagnostics.get('global strategy')),
            ('Preliminary local search', 'Succeeded' if preliminary_success else 'Unresolved'),
            ('Final recognition status', status),
            ('Complete-board acceptance', _status(validation) if validation is not None else 'Not performed'),
            ('Final rejection reasons', _reasons(getattr(validation, 'reasons', None)) if validation is not None else 'Not performed')]),
        _adaptive_section('Preliminary scale search', [
            ('Detector box (screenshot px)', getattr(detection, 'box', None)),
            ('Termination reason', search.termination), ('Search domain (screenshot px)', search.domain),
            ('Trial count', len(search.trials)), ('Selected nominal scale', adaptive.selected_scale),
            ('Preliminary pitch X / Y (source px)', (lattice.pitch_x, lattice.pitch_y) if lattice else None),
            ('Preliminary periodic origin X / Y (screenshot px)', (lattice.origin_x, lattice.origin_y) if lattice else None)])]
    for trial in search.trials:
        box = trial.known_box
        dimensions = (box[2]-box[0], box[3]-box[1]) if box is not None else (0, 0)
        selected = preliminary_success and trial is search.trials[-1]
        sections.append(_adaptive_section(f'Trial {trial.index}' + (' — selected' if selected else ''), [
            ('Nominal scale', trial.scale), ('Actual X / Y resize factors', trial.actual_scale),
            ('Source observation rectangle (screenshot px)', trial.source_box),
            ('Scaled observation dimensions (model px)', trial.scaled_size),
            ('Known rectangle (model canvas px)', box), ('Known dimensions (model px)', dimensions),
            ('Covers search domain', trial.covers_domain), ('Decoder status', trial.decoder_status),
            ('Candidate pitch (model px)', trial.candidate_pitch), ('Candidate pitch (source px)', trial.source_pitch),
            ('Locally accepted', trial.local_accepted), ('Local rejection reasons', _reasons(trial.reasons)),
            ('Inference time (ms)', trial.inference_ms), ('Recognition time (ms)', trial.recognition_ms)]))
    crop = adaptive.final_crop
    xs = sorted({tile.box[0] for tile in plan.tiles}) if plan else []
    ys = sorted({tile.box[1] for tile in plan.tiles}) if plan else []
    canvas = plan.tiles[0].image.size if plan and plan.tiles else None
    dx = tuple(b-a for a, b in zip(xs, xs[1:]))
    dy = tuple(b-a for a, b in zip(ys, ys[1:]))
    sections.append(_adaptive_section('Final observation planning', [
        ('Requested crop (screenshot px)', crop),
        ('Source crop dimensions (px)', (crop[2]-crop[0], crop[3]-crop[1]) if crop else None),
        ('Requested crop extends beyond screenshot', grid.crop.clipped if crop else None),
        ('Pitch-relative padding X / Y (source px)', adaptive.pitch_padding),
        ('Actual X / Y resize factors', adaptive.actual_scale),
        ('Scaled crop dimensions (model px)', plan.transform.resized_size if plan else None),
        ('Model input dimensions (px)', canvas), ('Tile arrangement (columns, rows)', plan.layout if plan else None),
        ('Final observation count', len(adaptive.observations)),
        ('Horizontal strides (model px)', dx if plan else None), ('Vertical strides (model px)', dy if plan else None),
        ('Horizontal overlaps (model px)', tuple(canvas[0]-d for d in dx) if plan else None),
        ('Vertical overlaps (model px)', tuple(canvas[1]-d for d in dy) if plan else None)]))
    if plan:
        sections.append(_adaptive_section('Final tile positions', [
            (f'Tile {i+1} rectangle (scaled crop px)', tile.box) for i, tile in enumerate(plan.tiles)]))
    sections.append(_adaptive_section('Inference counts and timings', [
        ('Preliminary model calls', len(search.trials)), ('Final model calls', adaptive.final_model_calls),
        ('Reused predictions', adaptive.reused_predictions), ('Search wall time (ms)', adaptive.search_ms),
        ('Final preparation time (ms)', adaptive.final_preparation_ms),
        ('Final observation time (ms)', adaptive.final_observation_ms), ('Global recognition time (ms)', adaptive.global_ms),
        ('Model forward time (ms)', grid.timings.get('phase forward ms'))]))
    return tuple(sections)


def _space(grid):
    mode = grid.diagnostics.get('mode')
    if mode == 'whole':
        return 'Resized crop pixels (valid region, padding removed)'
    if mode == 'tiled':
        return 'Crop pixels (native resolution)'
    if mode == 'adaptive':
        return 'Scaled final crop pixels'
    return 'Unavailable (inference mode not recorded)'


def _status(validation):
    accepted = getattr(validation, 'accepted', None)
    if accepted is True:
        return 'Accepted'
    if accepted is False:
        return 'Incomplete' if getattr(validation, 'status', None) == 'incomplete' else 'Rejected'
    return 'Unavailable'


def _extent(validation):
    geometry = getattr(validation, 'geometry', None)
    if geometry is None:
        return [('Board extent', None)]
    xs, ys = geometry.x_edges, geometry.y_edges
    return [('Rows', geometry.rows), ('Columns', geometry.columns),
            ('Left edge (px)', xs[0] if len(xs) else None),
            ('Right edge (px)', xs[-1] if len(xs) else None),
            ('Top edge (px)', ys[0] if len(ys) else None),
            ('Bottom edge (px)', ys[-1] if len(ys) else None),
            ('X lattice index range', geometry.x_indices),
            ('Y lattice index range', geometry.y_indices)]


def _measurements(validation):
    measurements = getattr(validation, 'measurements', None)
    if not isinstance(measurements, dict):
        return [('Measurements', None)]
    # Only scalar values are suitable for this compact view; retain zero/False.
    values = [(str(key), value) for key, value in measurements.items()
              if value is None or isinstance(value, (str, Number, bool))]
    if len(values) > 40:
        return values[:40] + [('Additional scalar measurements', len(values) - 40)]
    return values if values else [('Measurements', '(no scalar measurements recorded)')]


def _experimental_sections(validation):
    if getattr(validation, 'strategy', None) != 'd7.6':
        return ()
    experimental = getattr(validation, 'experimental', {})
    rectangle = experimental.get('rectangle')
    summary = [('Interpretation', 'Candidate evidence; acceptance is determined by validation'),
               ('Rectangle score', getattr(getattr(rectangle, 'rectangle', None), 'score', None)),
               ('Interior coverage', getattr(rectangle, 'interior_coverage', None)),
               ('Mean interior occupancy', getattr(rectangle, 'mean_interior_occupancy', None)),
               ('Explained occupancy fraction', getattr(rectangle, 'explained_occupancy_fraction', None))]
    sections = [_section('Experimental rectangle', summary)]
    for side, data in getattr(validation, 'boundaries', {}).items():
        continuity = data.get('continuity', {})
        term = data.get('termination', {})
        alternatives = data.get('alternatives', {})
        segments = continuity.get('segments', [])
        def minimum(key):
            values = [s[key] for s in segments if s.get(key) is not None]
            return min(values) if values else None
        sections.append(_section(f'Experimental {side} boundary', [
            ('Inward margin', getattr(alternatives.get('inward'), 'normalized_margin', None)),
            ('Outward margin', getattr(alternatives.get('outward'), 'normalized_margin', None)),
            ('Minimum interior strip coverage', minimum('interior_coverage')),
            ('Minimum exterior strip coverage', minimum('exterior_coverage')),
            ('Observable fraction', continuity.get('observable_fraction')),
            ('Mean transition', continuity.get('mean_transition')),
            ('Exterior supported segments', continuity.get('exterior_supported_count')),
            ('Exterior supported fraction', continuity.get('exterior_supported_fraction')),
            ('Longest exterior support run', continuity.get('longest_supported_run')),
            ('Longest possible conflict run', continuity.get('longest_possible_conflict_run')),
            ('Termination samples', term.get('count')),
            ('Median termination residual (cells)', term.get('median_residual_cells')),
            ('Termination outliers', term.get('outlier_count'))]))
    return tuple(sections)


def _reasons(reasons):
    return None if reasons is None else ('; '.join(reasons) if reasons else '(none recorded)')


def _observation_space(grid):
    mode = grid.diagnostics.get('mode')
    if mode == 'whole':
        return 'Resized crop pixels (valid region, padding removed)'
    if mode == 'tiled':
        return 'Tile-local pixels (native resolution)'
    if mode == 'adaptive':
        return 'Known observation rectangle pixels at selected scale'
    return 'Unavailable (inference mode not recorded)'


def _array_info(array):
    return (getattr(array, 'shape', None), str(array.dtype) if hasattr(array, 'dtype') else None)


def _observation_sections(grid, observation, identity):
    box = getattr(observation, 'box', None)
    local_box = (0, 0, box[2]-box[0], box[3]-box[1]) if box is not None else None
    transform = getattr(observation, 'input_transform', None)
    full = getattr(observation, 'full_fields', None)
    valid = getattr(observation, 'fields', None)
    input_array = getattr(observation, 'input_array', None)
    decoded = getattr(observation, 'decoding', None)
    local = getattr(observation, 'local_validation', None)
    full_shape, full_dtype = _array_info(full)
    valid_shape, valid_dtype = _array_info(valid)
    input_shape, input_dtype = _array_info(input_array)
    accepted = getattr(local, 'local_accepted', None)
    local_status = 'Accepted' if accepted is True else 'Rejected' if accepted is False else 'Unavailable'
    return (
        _section('Observation', [('Observation index (zero-based)', identity.observation_index),
            ('Inference mode', grid.diagnostics.get('mode')), ('Coordinate space', _observation_space(grid)),
            ('Observation bounds (local px)', local_box), ('Box coordinate space', _space(grid)),
            ('Observation box (px)', box), ('Source bounds coordinate space', 'Screenshot pixels'),
            ('Source bounds (px)', observation_source_bounds(grid, observation))]),
        _section('Model input and preprocessing', [('Input shape (CHW)', input_shape), ('Input dtype', input_dtype),
            ('Input dimensions (width, height)', getattr(transform, 'canvas_size', None)),
            ('Representation', getattr(observation, 'input_representation', None)),
            ('Resize method', getattr(observation, 'resize_method', None)),
            ('Source dimensions', getattr(transform, 'source_size', None)),
            ('Resized dimensions', getattr(transform, 'resized_size', None)),
            ('Canvas offset', getattr(transform, 'offset', None)),
            ('Scale X', getattr(transform, 'scale_x', None)), ('Scale Y', getattr(transform, 'scale_y', None)),
            ('Known rectangle (model canvas px)', getattr(observation, 'known_box', None)),
            ('Padding left, top, right, bottom (px)', getattr(observation, 'padding', None))]),
        _section('Decoder and local validation', [('Decoder status', getattr(decoded, 'status', None)),
            ('Decoder reasons', _reasons(getattr(decoded, 'reasons', None))),
            ('Returned hypotheses', len(decoded.hypotheses) if decoded is not None else None),
            ('Local validation status', local_status),
            ('Local rejection reasons', _reasons(getattr(local, 'local_reasons', None)))]),
        _section('Local support measurements', _measurements(local)),
        _section('Diagnostic artifacts', [('Model input retained', input_array is not None),
            ('Full activated fields retained', full is not None), ('Full fields shape (CHW)', full_shape),
            ('Full fields dtype', full_dtype), ('Valid fields retained', valid is not None),
            ('Valid fields shape (CHW)', valid_shape), ('Valid fields dtype', valid_dtype),
            ('Decoder retained', decoded is not None), ('Local validation retained', local is not None)]))


def _hypothesis_sections(grid, observation, hypothesis, identity):
    x, y = hypothesis.x, hypothesis.y
    xe, ye = hypothesis.x_evidence, hypothesis.y_evidence
    applicability = hypothesis_validation(observation, identity.hypothesis_index)
    local = getattr(observation, 'local_validation', None) if applicability.startswith('Evaluated ') else None
    return (
        _section('Hypothesis', [('Observation index (zero-based)', identity.observation_index),
            ('Hypothesis index (zero-based)', identity.hypothesis_index),
            ('Decoder rank (one-based)', identity.hypothesis_index + 1),
            ('Score (not calibrated confidence)', hypothesis.score),
            ('Square preference', hypothesis.square_preference), ('Prior contribution', hypothesis.prior_contribution),
            ('Coordinate space', _observation_space(grid))]),
        _section('Local lattice and equivalent boundaries', [('Pitch X (px)', x.pitch), ('Pitch Y (px)', y.pitch),
            ('Periodic origin X (px modulo pitch)', xe.origin_mod_pitch),
            ('Periodic origin Y (px modulo pitch)', ye.origin_mod_pitch),
            ('Left equivalent boundary (px)', x.origin), ('Right equivalent boundary (px)', x.end),
            ('Top equivalent boundary (px)', y.origin), ('Bottom equivalent boundary (px)', y.end),
            ('Boundary meaning', 'Local equivalent lattice boundaries; physical termination not implied')]),
        _section('Visible occupancy crossings', [('Coordinate space', _observation_space(grid)),
            ('Left crossing (px)', x.visible_start), ('Right crossing (px)', x.visible_end),
            ('Top crossing (px)', y.visible_start), ('Bottom crossing (px)', y.visible_end),
            ('Left censored', x.start_censored), ('Right censored', x.end_censored),
            ('Top censored', y.start_censored), ('Bottom censored', y.end_censored)]),
        _section('Selected frequency evidence', [('X candidate pitch', xe.pitch), ('X coherence', xe.coherence),
            ('X magnitude', xe.magnitude), ('Y candidate pitch', ye.pitch), ('Y coherence', ye.coherence),
            ('Y magnitude', ye.magnitude), ('Interpretation', 'Evidence; not calibrated confidence')]),
        _section('Local validation', [('Applicability', applicability),
            ('Reasons', _reasons(getattr(local, 'local_reasons', None)))]),
        _section('Local support measurements', _measurements(local)))


def _inspector_sections(snapshot, identity):
    """Resolve an ID once and describe only fields present in stored results."""
    if snapshot is None or snapshot.node(identity) is None:
        return ()
    data = snapshot.resolve(identity)
    if identity.kind == 'detection':
        x1, y1, x2, y2 = data.box
        return (_section('Detection', [
            ('Class', data.name), ('Class ID', None),
            ('Detection index (zero-based)', identity.index),
            ('Confidence', data.confidence), ('Coordinate space', 'Screenshot pixels'),
            ('Left (px)', x1), ('Top (px)', y1), ('Right (px)', x2), ('Bottom (px)', y2),
            ('Width (px)', x2 - x1), ('Height (px)', y2 - y1)]),)

    grid = snapshot.grid(identity)
    if grid is None:
        return ()
    compact = getattr(grid, "compact_result", None)
    if compact is not None:
        geometry = compact.candidate_geometry
        lattice = compact.final_lattice
        sections = [_section('Compact geometry', [
            ('Status', compact.status), ('Accepted', compact.accepted),
            ('Reasons', _reasons(compact.reasons)), ('Coordinate space', 'Screenshot pixels'),
            ('Rows', None if geometry is None else geometry.rows),
            ('Columns', None if geometry is None else geometry.columns),
            ('Physical box (px)', compact.physical_box),
            ('Origin X (px)', getattr(lattice, 'origin_x', None)),
            ('Origin Y (px)', getattr(lattice, 'origin_y', None)),
            ('Pitch X (px)', getattr(lattice, 'pitch_x', None)),
            ('Pitch Y (px)', getattr(lattice, 'pitch_y', None)),
            ('Selected scale', compact.selected_scale),
            ('Search termination', compact.search.termination),
        ])]
        if compact.validation is not None:
            consensus = compact.validation.consensus
            sections.append(_section('Boundary consensus', [('Total disagreement (cells)', consensus.total_disagreement)]))
            for side, vote in consensus.sides.items():
                sections.append(_section(side.title(), [('Status', vote.status), ('Index', vote.lattice_index),
                    ('Position (px)', vote.physical_position), ('Votes', vote.vote_count),
                    ('Disagreement (cells)', vote.disagreement)]))
        return tuple(sections)
    detection_index = snapshot.detection_index(identity)
    detection = snapshot.result.detections[detection_index] if detection_index is not None else None
    validation = grid.validation
    if identity.kind == 'preliminary':
        if isinstance(grid.phase_data, dict) and grid.phase_data.get('adaptive') is not None:
            return tuple(s for s in _adaptive_sections(grid, detection) if s.title == 'Preliminary scale search' or s.title.startswith('Trial '))
        return (_section('Preliminary search', [('Trial count', len(data))]),)
    if identity.kind == 'observations':
        return (_section('Observations', [('Count', len(data)), ('Inference mode', grid.diagnostics.get('mode'))]),)
    if identity.kind == 'observation':
        sections = _observation_sections(grid, data, identity)
        if identity.observation_index < 0 and isinstance(grid.phase_data, dict) and grid.phase_data.get('adaptive') is not None:
            trial = grid.phase_data['adaptive'].search.trials[-identity.observation_index-1]
            sections += tuple(s for s in _adaptive_sections(grid, detection) if s.title.startswith(f'Trial {trial.index} —') or s.title == f'Trial {trial.index}')
        return sections
    if identity.kind == 'hypothesis':
        return _hypothesis_sections(grid, snapshot.observation(identity), data, identity)
    if identity.kind == 'geometry':
        if isinstance(grid.phase_data, dict) and grid.phase_data.get('adaptive') is not None:
            return _adaptive_sections(grid, detection)
        crop = grid.crop
        x1, y1, x2, y2 = crop.box
        mode = grid.diagnostics.get('mode')
        if mode == 'tiled' and grid.heatmaps is None:
            phase = grid.phase_data
            observations = phase.get('observations') if isinstance(phase, dict) else None
            heatmaps = ('Tile fields retained in observations' if observations and
                        any(getattr(o, 'fields', None) is not None for o in observations) else 'Unavailable')
        elif grid.heatmaps is None:
            heatmaps = 'Unavailable'
        elif mode == 'tiled':
            heatmaps = 'Placeholder; tile fields retained in observations'
        elif mode == 'whole':
            heatmaps = 'Available'
        else:
            heatmaps = 'Stored; interpretation unavailable'
        phase = grid.phase_data
        observations = phase.get('observations') if isinstance(phase, dict) else None
        index = snapshot.detection_index(identity)
        diagnostics = [(key, grid.diagnostics[key]) for key in
                       ('image dimensions', 'crop dimensions', 'model input dimensions',
                        'valid resized region', 'tile layout (columns, rows)', 'tile count',
                        'local valid tiles', 'local valid', 'complete-board validity',
                        'adaptive status', 'search termination', 'attempted scales',
                        'search domain (screenshot px)', 'preliminary lattice (screenshot px)',
                        'selected scale', 'final crop (screenshot px)', 'pitch padding (source px)',
                        'actual final scale (x, y)', 'final tile boxes (scaled crop px)',
                        'preliminary trials', 'tile strides (x, y) model px',
                        'tile overlaps (x, y) model px', 'final scaled crop dimensions',
                        'preliminary model calls', 'final model calls', 'reused predictions')
                       if key in grid.diagnostics]
        return (
            _section('Geometry result', [
                ('Originating detection index (zero-based)', index),
                ('Stored detection index (zero-based)', grid.detection_index),
                ('Decoder status', getattr(grid.decoding, 'status', None)),
                ('Validation status', _status(validation)), ('Inference mode (recorded)', mode)]
                + ([('Other run settings', None)] if snapshot.result.geometry_provenance is None else [])),
            _section('Input crop', [('Coordinate space', 'Screenshot pixels'),
                ('Left (px)', x1), ('Top (px)', y1), ('Right (px)', x2), ('Bottom (px)', y2),
                ('Width (px)', x2-x1), ('Height (px)', y2-y1), ('Clipped', crop.clipped)]),
            _section('Stored outputs', [('Fitted lattice', getattr(validation, 'lattice', None) is not None),
                ('Validation', validation is not None), ('Heatmaps', heatmaps),
                ('Global phase data', isinstance(phase, dict) and phase.get('global') is not None),
                ('Observations', len(observations) if observations is not None else None),
                ('Screenshot-coordinate hypotheses', len(grid.hypotheses))]),
            _section('Recorded diagnostics', diagnostics or [('Diagnostics', None)]))
    if identity.kind == 'lattice':
        return (_section('Fitted lattice', [('Coordinate space', _space(grid)),
            ('Origin X (px)', getattr(data, 'origin_x', None)), ('Origin Y (px)', getattr(data, 'origin_y', None)),
            ('Pitch X (px)', getattr(data, 'pitch_x', None)), ('Pitch Y (px)', getattr(data, 'pitch_y', None)),
            ('Residual X (px)', getattr(data, 'residual_x', None)), ('Residual Y (px)', getattr(data, 'residual_y', None)),
            ('Ambiguous', getattr(data, 'ambiguous', None)),
            ('Inlier observations', len(data.inliers) if hasattr(data, 'inliers') else None),
            ('Rejected observations', len(data.rejected) if hasattr(data, 'rejected') else None)]),
            _section('Validation-derived board extent', [('Coordinate space', _space(grid))] + _extent(validation)))
    if identity.kind == 'validation':
        reasons = getattr(data, 'reasons', None)
        reason_text = None if reasons is None else ('; '.join(reasons) if reasons else '(none recorded)')
        return (_section('Board validation', [('Status', _status(data)), ('Strategy', getattr(data, 'strategy', None)), ('Reasons', reason_text)]),
                _section('Validation-derived board extent', [('Coordinate space', _space(grid))] + _extent(data)),
                _section('Validation measurements', _measurements(data))) + _experimental_sections(data)
    return ()


def inspector_sections(snapshot, identity):
    sections = _inspector_sections(snapshot, identity)
    if not sections:
        return sections
    provenance = (snapshot.result.detection_provenance if identity.kind == 'detection'
                  else snapshot.result.geometry_provenance)
    if provenance is None:
        extra = _section('Inference provenance', [('Recorded provenance', None)])
    else:
        pairs = [('Requested device', provenance.requested_device),
             ('Resolved execution device', provenance.resolved_device),
             ('Loaded checkpoint', provenance.checkpoint_path), ('Model load ID', provenance.model_id),
             ('Checkpoint SHA-256', provenance.checkpoint_sha256 or provenance.fingerprint_status)]
        if identity.kind == 'detection':
            pairs += [('Requested YOLO image size', provenance.requested_image_size),
                  ('Effective YOLO image size', provenance.effective_image_size),
                  ('Confidence threshold', provenance.confidence)]
        else:
            pairs += [('Recognition policy', 'Compact boundary-first'),
                      ('Initial search padding (px)', provenance.padding),
                      ('Inference batch size', provenance.batch_size)]
        extra = _section('Inference provenance', pairs)
    sections += (extra,)
    grid = snapshot.grid(identity)
    if identity.kind != 'detection' and grid is not None and grid.diagnostics.get('mode') == 'adaptive':
        def readable(text):
            parts = text.split(', ')
            pattern = r'[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+'
            return ', '.join(format(float(p), '.6g') if re.fullmatch(pattern, p) else p for p in parts)
        sections = tuple(Section(s.title, tuple(Property(p.name, readable(p.value)) for p in s.properties)) for s in sections)
    return sections


def property_report(sections):
    """Copy the exact values displayed in the property table."""
    return '\n\n'.join(section.title + '\n' + '\n'.join(
        f'{prop.name}: {prop.value}' for prop in section.properties) for section in sections)
