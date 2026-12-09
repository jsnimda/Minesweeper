"""Read-only property presentation over the authoritative recognition snapshot."""
from dataclasses import dataclass
from numbers import Number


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
    return (_section('Geometry result', [
        ('Originating detection index (zero-based)', snapshot.detection_index(identity)),
        ('Stored detection index (zero-based)', grid.detection_index),
        ('Status', 'Unavailable'),
    ]),)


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
    return sections


def property_report(sections):
    """Copy the exact values displayed in the property table."""
    return '\n\n'.join(section.title + '\n' + '\n'.join(
        f'{prop.name}: {prop.value}' for prop in section.properties) for section in sections)
