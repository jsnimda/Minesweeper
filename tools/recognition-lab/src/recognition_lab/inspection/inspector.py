"""Read-only property presentation over the authoritative recognition snapshot."""
from dataclasses import dataclass
from numbers import Number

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
        sections = [_section('Compact geometry', [
            ('Geometry inference method', INFERENCE_POLICIES.get(getattr(compact, 'inference_policy', None))),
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
    return (_section('Geometry result', [
        ('Originating detection index (zero-based)', snapshot.detection_index(identity)),
        ('Stored detection index (zero-based)', grid.detection_index),
        ('Status', 'Unavailable'),
    ]),)


def inspector_sections(snapshot, identity):
    sections = _inspector_sections(snapshot, identity)
    if not sections:
        return sections
    if identity.kind == 'cell':
        result = snapshot.resolve(identity)
        sections = (_section('Cell recognition', [
            ('Rows', result.board.rows), ('Columns', result.board.columns),
            ('Valid extractions', int(result.board.extraction_valid.sum())),
            ('Result', result.summary()),
        ]),) + sections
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
