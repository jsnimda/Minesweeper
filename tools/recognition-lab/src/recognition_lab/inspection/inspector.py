"""Read-only property presentation over the authoritative recognition snapshot."""
from dataclasses import dataclass
from numbers import Number

from ..recognition.state import SOLVER_KINDS
from .observation_view import canvas_bounds, observation_role
from grid_geometry.recognition.inference_policy import INFERENCE_POLICIES, SPARSE_TILES
from grid_geometry.recognition.observation_planning import known_rectangle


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


def _reasons(reasons):
    return None if reasons is None else ('; '.join(reasons) if reasons else '(none recorded)')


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
    compact = grid.compact_result
    tile = snapshot.prepared(identity)
    if tile is not None:
        known = known_rectangle(tile.known_mask)
        sections = [_section('Observation input', [
            ('Coordinate space', 'Model-input pixels'),
            ('Canvas size (px)', tile.image.size),
            ('Tile box (scaled crop px)', tile.box),
            ('Known rectangle (input px)', known),
            ('Known pixels', int(tile.known_mask.sum())),
            ('Total pixels', int(tile.known_mask.size)),
            ('Known fraction', float(tile.known_mask.mean())),
            ('Actual scale X', tile.crop_transform.scale_x),
            ('Actual scale Y', tile.crop_transform.scale_y),
            ('Canvas bounds (screenshot px)', canvas_bounds(tile)),
            ('Known bounds (screenshot px)', None if known is None else
             tuple(map(float, tile.input_to_screen(known)))),
            ('Requested crop (screenshot px)', tile.requested_box),
        ])]
        if identity.kind == 'trial':
            lattice = data.observation.lattice
            sections.insert(0, _section('Preliminary trial', [
                ('Index (zero-based)', identity.subindex), ('Requested scale', data.scale),
                ('Covers search domain', data.covers_domain),
                ('Selected', compact.search.selected_trial is data),
                ('Local lattice fitted', data.local_accepted), ('Reasons', _reasons(data.reasons)),
                ('Pitch (input px)', data.candidate_pitch), ('Pitch (screenshot px)', data.source_pitch),
                ('Origin (screenshot px)', None if lattice is None else (lattice.origin_x, lattice.origin_y)),
                ('Inference (ms)', data.inference_ms), ('Recognition (ms)', data.recognition_ms),
            ]))
        else:
            search = compact.boundary_search
            role = observation_role(search, identity.subindex)
            sides = sorted({chain.side for chain in search.chains
                            if chain.initial_index == identity.subindex})
            sections.insert(0, _section('Boundary-search observation', [
                ('Index (zero-based)', identity.subindex), ('Role', role),
                ('Compact evidence available', data.predicted),
                ('Initially assigned sides', (tuple(sides) or 'None') if role == 'Initial' else None),
            ]))
        return tuple(sections)
    if identity.kind == 'preliminary':
        return (_section('Preliminary search', [
            ('Search domain (screenshot px)', data.domain), ('Trials', len(data.trials)),
            ('Termination', data.termination), ('Selected scale', data.selected_scale),
            ('Selected trial', None if data.selected_trial is None else data.selected_trial.index),
        ]),)
    if identity.kind == 'plan':
        plan = data.prepared
        pairs = [
            ('Geometry inference method', INFERENCE_POLICIES[plan.inference_policy]),
            ('Requested region (screenshot px)', plan.requested_box),
            ('Scaled raster (px)', plan.transform.resized_size),
            ('Tiles', len(plan.tiles)),
        ]
        if plan.layout is None:
            pairs.append(('Reference full layout (columns, rows)', plan.reference_layout))
        else:
            pairs.append(('Layout (columns, rows)', plan.layout))
        if plan.inference_policy == SPARSE_TILES:
            for index, (tile, sides) in enumerate(zip(plan.tiles, data.expected_sides)):
                pairs.append((f'Tile {index} bounds (screenshot px)', canvas_bounds(tile)))
                pairs.append((f'Tile {index} expected sides', sides or 'None'))
        return (_section('Initial observation plan', pairs),)
    if identity.kind == 'observations':
        initial = len(set(data.initial_indices))
        return (_section('Boundary-search observations', [
            ('Unique observations', len(data.observations)), ('Initial', initial),
            ('Retry-only', len(data.observations) - initial),
            ('With compact evidence', sum(obs.predicted for obs in data.observations)),
        ]),)
    if compact is not None:
        geometry = compact.candidate_geometry
        lattice = compact.final_lattice
        sections = [compact_geometry_section(
            status=compact.status, accepted=compact.accepted, reasons=compact.reasons,
            rows=None if geometry is None else geometry.rows,
            columns=None if geometry is None else geometry.columns,
            inference_method=INFERENCE_POLICIES.get(getattr(compact, 'inference_policy', None)),
            physical_box=compact.physical_box,
            origin_x=getattr(lattice, 'origin_x', None), origin_y=getattr(lattice, 'origin_y', None),
            pitch_x=getattr(lattice, 'pitch_x', None), pitch_y=getattr(lattice, 'pitch_y', None),
            selected_scale=compact.selected_scale, termination=compact.search.termination,
        )]
        if compact.validation is not None:
            consensus = compact.validation.consensus
            sections.append(_section('Boundary consensus', [('Total disagreement (cells)', consensus.total_disagreement)]))
            for side, vote in consensus.sides.items():
                sections.append(boundary_side_section(
                    side, status=vote.status, index=vote.lattice_index, position=vote.physical_position,
                    votes=vote.vote_count, disagreement=vote.disagreement,
                ))
        return tuple(sections)
    return (geometry_result_section(snapshot.detection_index(identity), grid.detection_index),)


def geometry_result_section(associated_index, stored_index):
    return _section('Geometry result', [
        ('Originating detection index (zero-based)', associated_index),
        ('Stored detection index (zero-based)', stored_index),
        ('Status', None),
    ])


def compact_geometry_section(*, status, accepted, reasons, rows, columns,
                             inference_method=None, physical_box=None,
                             origin_x=None, origin_y=None, pitch_x=None, pitch_y=None,
                             selected_scale=None, termination=None):
    return _section('Compact geometry', [
        ('Geometry inference method', inference_method),
        ('Status', status), ('Accepted', accepted),
        ('Reasons', _reasons(reasons)), ('Coordinate space', 'Screenshot pixels'),
        ('Rows', rows), ('Columns', columns), ('Physical box (px)', physical_box),
        ('Origin X (px)', origin_x), ('Origin Y (px)', origin_y),
        ('Pitch X (px)', pitch_x), ('Pitch Y (px)', pitch_y),
        ('Selected scale', selected_scale), ('Search termination', termination),
    ])


def boundary_side_section(side, *, status=None, index=None, position=None, votes=None,
                          disagreement=None):
    return _section(side.title(), [('Status', status), ('Index', index),
                    ('Position (px)', position), ('Votes', votes),
                    ('Disagreement (cells)', disagreement)])


def group_section(kind, count):
    label = 'Game' if kind == 'game' else 'Unassociated detections'
    return _section(label, [('Detections', count)])


def cell_recognition_section(rows, columns, valid, summary):
    return _section('Cell recognition', [
        ('Rows', rows), ('Columns', columns), ('Valid extractions', valid), ('Result', summary),
    ])


def inspector_sections(snapshot, identity):
    if identity is not None and identity.kind in SOLVER_KINDS:
        from .component_inspection import solver_sections
        evidence = snapshot.resolve(identity) if snapshot is not None else None
        return solver_sections(identity, evidence) if evidence is not None else ()
    sections = _inspector_sections(snapshot, identity)
    if not sections:
        return sections
    if identity.kind == 'cell':
        result = snapshot.resolve(identity)
        board = result.board
        sections = (cell_recognition_section(board.rows, board.columns,
                                             int(board.extraction_valid.sum()), result.summary()),) + sections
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
                      ('Geometry inference method', INFERENCE_POLICIES[provenance.inference_policy]),
                      ('Initial search padding (px)', provenance.padding),
                      ('Inference batch size', provenance.batch_size)]
        extra = _section('Inference provenance', pairs)
    sections += (extra,)
    return sections


def property_report(sections):
    """Copy the exact values displayed in the property table."""
    return '\n\n'.join(section.title + '\n' + '\n'.join(
        f'{prop.name}: {prop.value}' for prop in section.properties) for section in sections)
