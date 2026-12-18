"""Deterministic, in-memory illustrative records and exact pixel composition."""
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
from PIL import Image, ImageDraw, ImageFont


class ArtifactType(Enum):
    NONE = 'none'
    REGIONAL_CAPTURE = 'regional_capture'
    RECOGNITION = 'recognition'
    VALIDATION = 'validation'
    SOLVER_ANALYSIS = 'solver_analysis'
    CLICK_BATCH = 'click_batch'


@dataclass(frozen=True)
class Record:
    id: str
    name: str
    detail: str
    kind: str
    children: tuple = ()
    artifact: ArtifactType = ArtifactType.NONE


def operation(id, name, detail, *, capture=False):
    return Record(id, name, detail, 'operation', (),
                  ArtifactType.REGIONAL_CAPTURE if capture else ArtifactType.NONE)


def iteration(id, children, detail='Completed · 1.4 s'):
    return Record(id, 'Iteration', detail, 'iteration', tuple(children))


def execution(id, name, category, detail, children):
    return Record(id, name, detail, category, tuple(children))


PREVIEW = (Record('S-001', 'Session', 'Example session · image IMG-001', 'session', (
    execution('E-001', 'Run All', 'Recognition', 'Completed · 840 ms · image IMG-001', (
        operation('O-001', 'Recognition', 'Completed · 800 ms · image IMG-001'),
        operation('O-002', 'Validation', 'Accepted · 40 ms'))),
    execution('E-002', 'Run All', 'Recognition', 'Completed · 790 ms · image IMG-001', (
        operation('O-003', 'Recognition', 'Completed · 750 ms · image IMG-001'),
        operation('O-004', 'Validation', 'Accepted · 40 ms'))),
    execution('E-003', 'Play next step', 'Gameplay', 'Completed · 1.2 s', (
        iteration('I-001', (
            operation('O-005', 'Click', 'Completed · 40 ms'),
            operation('O-006', 'Capture', 'Intermediate capture · 220 ms', capture=True),
            operation('O-007', 'Recognition', 'Completed · 250 ms'),
            operation('O-008', 'Validation', 'Rejected observation · 40 ms'),
            operation('O-009', 'Recapture', 'Final capture · 220 ms', capture=True),
            operation('O-010', 'Recognition', 'Completed · 260 ms'),
            operation('O-011', 'Validation', 'Accepted · 40 ms'),
            operation('O-012', 'Solver analysis', 'Completed · 130 ms')), 'Completed · 1.2 s'),)),
    execution('E-004', 'Recapture and analyze', 'Gameplay', 'Failed · 1.1 s', (
        operation('O-013', 'Recapture', 'Completed · 250 ms', capture=True),
        operation('O-014', 'Recognition', 'Completed · 700 ms'),
        operation('O-015', 'Validation', 'Rejected observation · 150 ms'))),
    execution('E-005', 'Timed gameplay', 'Gameplay', 'Cancelled · 3.0 s', (
        iteration('I-002', (
            operation('O-016', 'Click', 'Completed · 100 ms'),
            operation('O-017', 'Capture', 'Completed · 300 ms', capture=True),
            operation('O-018', 'Recognition', 'Completed · 700 ms'),
            operation('O-019', 'Validation', 'Accepted · 100 ms'),
            operation('O-020', 'Solver analysis', 'Completed · 200 ms'))),
        iteration('I-003', (
            operation('O-021', 'Click', 'Completed · 100 ms'),
            operation('O-022', 'Capture', 'Completed · 300 ms', capture=True),
            operation('O-023', 'Recognition', 'Completed · 700 ms'),
            operation('O-024', 'Validation', 'Accepted · 100 ms'),
            operation('O-025', 'Solver analysis', 'Cancelled · 400 ms')), 'Cancelled · 1.6 s'))),
)),)


ARTIFACT_TYPES = {
    **{key: ArtifactType.RECOGNITION for key in ('O-001', 'O-003', 'O-007', 'O-010', 'O-014', 'O-018', 'O-023')},
    **{key: ArtifactType.VALIDATION for key in ('O-002', 'O-004', 'O-008', 'O-011', 'O-015', 'O-019', 'O-024')},
    **{key: ArtifactType.SOLVER_ANALYSIS for key in ('O-012', 'O-020', 'O-025')},
    **{key: ArtifactType.CLICK_BATCH for key in ('O-005', 'O-016', 'O-021')},
}


def _type_records(record):
    return replace(record, artifact=ARTIFACT_TYPES.get(record.id, record.artifact),
                   children=tuple(_type_records(child) for child in record.children))


PREVIEW = tuple(_type_records(record) for record in PREVIEW)


@dataclass(frozen=True)
class Capture:
    id: str
    series: str
    index: int
    rect: tuple[int, int, int, int]
    color: tuple[int, int, int]
    stage: int
    inputs: tuple[str, ...]


CAPTURES = {c.id: c for c in (
    Capture('O-006', 'play', 0, (12, 0, 48, 52), (210, 120, 65), 1, ('IMG-001', 'O-005')),
    Capture('O-009', 'play', 1, (24, 0, 62, 68), (65, 165, 210), 1, ('IMG-001', 'O-008')),
    Capture('O-013', 'refresh', 0, (24, 18, 55, 45), (190, 95, 110), 0, ('IMG-001',)),
    Capture('O-017', 'timed', 0, (10, 0, 52, 55), (110, 190, 110), 1, ('IMG-001', 'O-016')),
    Capture('O-022', 'timed', 1, (40, 0, 50, 70), (190, 165, 70), 2, ('O-017', 'O-021')),
)}


# Two mines are at (0, 0) and (3, 5); positions are zero-based.
BOARD = (('F','1','C','C','C','C','C'),
         ('1','1','0','C','C','C','C'),
         ('0','0','0','0','1','1','1'),
         ('0','0','0','0','1','C','1'),
         ('0','0','0','0','1','1','1'))


def board_labels(revealed=0):
    return tuple(tuple('0' if (revealed >= 1 and (row, col) == (0, 2)) or
                       (revealed >= 2 and (row, col) == (0, 3)) else value
                       for col, value in enumerate(cells)) for row, cells in enumerate(BOARD))


def board_image(revealed=0, *, labels=None):
    image = Image.new('RGB', (112, 80), (190, 190, 190))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for row, cells in enumerate(board_labels(revealed) if labels is None else labels):
        for col, value in enumerate(cells):
            x, y = col * 16, row * 16
            covered = value in ('C', 'F')
            draw.rectangle((x, y, x+15, y+15), fill=(185, 185, 185) if covered else (218, 218, 218), outline=(125, 125, 125))
            if covered:
                draw.line((x+1, y+14, x+1, y+1, x+14, y+1), fill='white', width=2)
                draw.line((x+14, y+2, x+14, y+14, x+2, y+14), fill=(105, 105, 105), width=2)
            if value == 'F':
                draw.line((x+8, y+3, x+8, y+12), fill=(30, 30, 30), width=1)
                draw.polygon(((x+7, y+3), (x+3, y+5), (x+7, y+7)), fill=(220, 30, 30))
            elif value not in ('C', '0'):
                draw.text((x+5, y+2), value, fill=(20, 50, 190), font=font)
    return np.array(image)


def base_image():
    return board_image()


def patch(capture):
    x, y, w, h = capture.rect
    pixels = board_image(revealed=capture.stage)[y:y+h, x:x+w].copy()
    if capture.id == 'O-006':
        pixels[4:6, 2:4] = (90, 90, 90)  # illustrative acquisition blemish
    return pixels


def applicable(capture):
    return sorted((c for c in CAPTURES.values() if c.series == capture.series and c.index <= capture.index),
                  key=lambda c: c.index)


def compose(capture, *, semantics='observed', as_of=None):
    """Compose acquired patches, optionally excluding observations not yet accepted."""
    if semantics not in ('observed', 'accepted'):
        raise ValueError(semantics)
    image = base_image()
    for item in applicable(capture):
        status = observation_status(item.id, as_of or capture.id)
        if status == 'not acquired' or (semantics == 'accepted' and status != 'accepted'):
            continue
        x, y, w, h = item.rect
        image[y:y+h, x:x+w] = patch(item)
    return image


def render(capture, mode, *, opacity=65, as_of=None):
    """Render exact-position observed or accepted preview pixels."""
    if mode == 'Raw capture':
        return patch(capture)
    accepted = mode == 'Accepted composite'
    image = compose(capture, semantics='accepted' if accepted else 'observed', as_of=as_of)
    x, y, w, h = capture.rect
    if mode == 'Capture focus':
        focused = image[y:y+h, x:x+w].copy()
        image = (image.astype(np.uint16) * (100 - opacity) // 100).astype(np.uint8)
        image[y:y+h, x:x+w] = focused
    elif mode == 'Capture provenance':
        composite = image.copy()
        image = (image.astype(np.uint16) * 35 // 100).astype(np.uint8)
        for item in applicable(capture):
            if observation_status(item.id, as_of or capture.id) == 'not acquired':
                continue
            px, py, pw, ph = item.rect
            source = composite[py:py+ph, px:px+pw].astype(np.uint16)
            tint = np.asarray(item.color, dtype=np.uint16)
            image[py:py+ph, px:px+pw] = ((source + tint) // 2).astype(np.uint8)
    elif mode not in ('Composite image', 'Observed composite', 'Accepted composite'):
        raise ValueError(mode)
    return image


def capture_boundaries(capture, mode, as_of):
    """Image-space rectangles for the visible historical capture overlays."""
    if mode == 'Raw capture':
        _, _, width, height = capture.rect
        return (((0, 0, width, height), True),)
    rectangles = []
    for item in applicable(capture):
        status = observation_status(item.id, as_of)
        if status == 'not acquired' or (mode == 'Accepted composite' and status != 'accepted'):
            continue
        rectangles.append((item.rect, item.id == capture.id))
    return tuple(rectangles)


@dataclass(frozen=True)
class Metadata:
    outcome: str = 'Unavailable'
    duration: str = 'Unavailable'
    image: str | None = None
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    solver: str | None = None
    properties: tuple[tuple[str, str], ...] = ()


META = {
    'S-001': Metadata('Illustrative session', image='IMG-001', outputs=('E-001', 'E-002', 'E-003', 'E-004', 'E-005')),
    'E-001': Metadata('Completed', '840 ms', 'IMG-001', outputs=('O-001', 'O-002')),
    'E-002': Metadata('Completed', '790 ms', 'IMG-001', outputs=('O-003', 'O-004')),
    'E-003': Metadata('Completed', '1.2 s', 'O-009', outputs=('I-001',), solver='O-012'),
    'E-004': Metadata('Failed', '1.1 s', 'O-013', outputs=('O-013', 'O-014', 'O-015')),
    'E-005': Metadata('Cancelled', '3.0 s', 'O-022', outputs=('I-002', 'I-003')),
    'I-001': Metadata('Completed', '1.2 s', 'O-009', outputs=('O-006', 'O-009', 'O-012'), solver='O-012'),
    'I-002': Metadata('Completed', '1.4 s', 'O-017', outputs=('O-017', 'O-020'), solver='O-020'),
    'I-003': Metadata('Cancelled', '1.6 s', 'O-022', outputs=('O-022', 'O-025')),
}


def _meta(identity, outcome, duration, image=None, inputs=(), outputs=(), solver=None, properties=()):
    META[identity] = Metadata(outcome, duration, image, inputs, outputs, solver, properties)


for identity, image, outcome, duration in (
    ('O-001', 'IMG-001', 'Completed', '800 ms'), ('O-003', 'IMG-001', 'Completed', '750 ms'),
    ('O-007', 'O-006', 'Completed', '250 ms'), ('O-010', 'O-009', 'Completed', '260 ms'),
    ('O-014', 'O-013', 'Completed', '700 ms'), ('O-018', 'O-017', 'Completed', '700 ms'),
    ('O-023', 'O-022', 'Completed', '700 ms')):
    _meta(identity, outcome, duration, image, (image,), (identity,))
for identity, image, source, duration in (
    ('O-002', 'IMG-001', 'O-001', '40 ms'), ('O-004', 'IMG-001', 'O-003', '40 ms'),
    ('O-011', 'O-009', 'O-010', '40 ms'), ('O-019', 'O-017', 'O-018', '100 ms'),
    ('O-024', 'O-022', 'O-023', '100 ms')):
    _meta(identity, 'Accepted', duration, image, (source,), (), properties=())
_meta('O-008', 'Rejected', '40 ms', 'O-006', ('O-007',), ('O-009',), properties=())
_meta('O-015', 'Rejected', '150 ms', 'O-013', ('O-014',), (), properties=())
for identity, image, validation, duration in (('O-012', 'O-009', 'O-011', '130 ms'), ('O-020', 'O-017', 'O-019', '200 ms')):
    _meta(identity, 'Completed', duration, image, (validation,), (f'SOL-{identity}',), identity)
_meta('O-025', 'Cancelled', '400 ms', None, ('O-024',), (), properties=(('Analysis', 'Unavailable · cancelled'),))
for identity, image, duration in (('O-005', 'IMG-001', '40 ms'), ('O-016', 'IMG-001', '100 ms'), ('O-021', 'O-017', '100 ms')):
    _meta(identity, 'Completed', duration, image, (), (), properties=(('Actions', 'Reveal (0, 3)' if identity == 'O-021' else 'Reveal (0, 2)'), ('Target cells', 'row 0, column 3' if identity == 'O-021' else 'row 0, column 2'), ('Action outcome', 'Completed · illustrative')))
for identity, capture in CAPTURES.items():
    duration = {'O-006':'220 ms', 'O-009':'220 ms', 'O-013':'250 ms', 'O-017':'300 ms', 'O-022':'300 ms'}[identity]
    x, y, w, h = capture.rect
    _meta(identity, 'Completed', duration, identity, ('IMG-001',), (identity,), properties=(
        ('Capture dimensions', f'{w} × {h} px'), ('Region', f'x={x}, y={y}, width={w}, height={h}'),
        ('Provenance', f'{capture.series} · capture {capture.index + 1} · synthetic'),
        ('Observation', 'Pending validation at capture time')))


# Recognition references are independent of labels and only exist after recognition.
RECOGNITION_FOR = {
    'E-001': 'O-001', 'E-002': 'O-003', 'E-003': 'O-010', 'E-004': 'O-014',
    'E-005': 'O-023', 'I-001': 'O-010', 'I-002': 'O-018', 'I-003': 'O-023',
    'O-001': 'O-001', 'O-002': 'O-001', 'O-003': 'O-003', 'O-004': 'O-003',
    'O-007': 'O-007', 'O-008': 'O-007', 'O-010': 'O-010', 'O-011': 'O-010',
    'O-012': 'O-010', 'O-014': 'O-014', 'O-015': 'O-014', 'O-018': 'O-018',
    'O-019': 'O-018', 'O-020': 'O-018', 'O-021': 'O-018', 'O-023': 'O-023',
    'O-024': 'O-023',
}


@dataclass(frozen=True)
class RecognitionArtifact:
    id: str
    input_image: str
    labels: tuple[tuple[str, ...], ...]
    mean_confidence: float
    min_confidence: float


@dataclass(frozen=True)
class ValidationArtifact:
    id: str
    recognition: str
    capture: str | None
    accepted: bool
    reason: str
    retry: str | None = None


@dataclass(frozen=True)
class SolverArtifact:
    id: str
    recognition: str
    validation: str
    safe: tuple[tuple[int, int], ...]
    mines: tuple[tuple[int, int], ...]
    unresolved: tuple[tuple[int, int], ...]
    probabilities: tuple[tuple[tuple[int, int], float | None], ...]
    mode: str
    method: str
    consistency: str
    completion: str
    nodes: int
    search_calls: int


@dataclass(frozen=True)
class ClickBatchArtifact:
    id: str
    input_image: str
    source_analysis: str | None
    actions: tuple[tuple[str, tuple[int, int]], ...]
    outcome: str


def _wrong(labels, cell, value):
    rows = [list(row) for row in labels]
    rows[cell[0]][cell[1]] = value
    return tuple(tuple(row) for row in rows)


RECOGNITIONS = {r.id: r for r in (
    RecognitionArtifact('O-001', 'IMG-001', board_labels(0), .97, .91),
    RecognitionArtifact('O-003', 'IMG-001', board_labels(0), .97, .91),
    RecognitionArtifact('O-007', 'O-006', _wrong(board_labels(1), (0, 2), '1'), .93, .40),
    RecognitionArtifact('O-010', 'O-009', board_labels(1), .97, .91),
    RecognitionArtifact('O-014', 'O-013', _wrong(board_labels(0), (2, 2), '1'), .93, .40),
    RecognitionArtifact('O-018', 'O-017', board_labels(1), .97, .91),
    RecognitionArtifact('O-023', 'O-022', board_labels(2), .97, .91),
)}
VALIDATIONS = {v.id: v for v in (
    ValidationArtifact('O-002', 'O-001', None, True, 'None'),
    ValidationArtifact('O-004', 'O-003', None, True, 'None'),
    ValidationArtifact('O-008', 'O-007', 'O-006', False, 'Cell (0, 2) confidence below threshold', 'O-009'),
    ValidationArtifact('O-011', 'O-010', 'O-009', True, 'None'),
    ValidationArtifact('O-015', 'O-014', 'O-013', False, 'Cell (2, 2) confidence below threshold'),
    ValidationArtifact('O-019', 'O-018', 'O-017', True, 'None'),
    ValidationArtifact('O-024', 'O-023', 'O-022', True, 'None'),
)}
# Recorded from the reference solver offline: flags are unresolved input cells,
# and unconstrained cells have no local probability without a mine total.
_SOLVER_SAFE = ((0, 3), (1, 3), (1, 4), (1, 5), (1, 6))
_SOLVER_MINES = ((0, 0), (3, 5))
_SOLVER_UNRESOLVED = ((0, 4), (0, 5), (0, 6))
_SOLVER_PROBABILITIES = (((0, 0), 1.), ((0, 3), 0.), ((0, 4), None), ((0, 5), None),
                         ((0, 6), None), ((1, 3), 0.), ((1, 4), 0.),
                         ((1, 5), 0.), ((1, 6), 0.), ((3, 5), 1.))
SOLVERS = {s.id: s for s in (
    SolverArtifact('O-012', 'O-010', 'O-011', _SOLVER_SAFE, _SOLVER_MINES, _SOLVER_UNRESOLVED,
                   _SOLVER_PROBABILITIES, 'Local probability · total mines unavailable · budget 10,000 nodes',
                   'Local probability', 'Consistent', 'Complete', 0, 0),
    SolverArtifact('O-020', 'O-018', 'O-019', _SOLVER_SAFE, _SOLVER_MINES, _SOLVER_UNRESOLVED,
                   _SOLVER_PROBABILITIES, 'Local probability · total mines unavailable · budget 10,000 nodes',
                   'Local probability', 'Consistent', 'Complete', 0, 0),
)}

CLICKS = {c.id: c for c in (
    ClickBatchArtifact('O-005', 'IMG-001', None, (('Reveal', (0, 2)),), 'Completed'),
    ClickBatchArtifact('O-016', 'IMG-001', None, (('Reveal', (0, 2)),), 'Completed'),
    ClickBatchArtifact('O-021', 'O-017', 'O-020', (('Reveal', (0, 3)),), 'Completed'),
)}


# Order reflects when each record becomes visible, not a future validation of a capture.
SERIES_EVENTS = {
    'play': ('O-005', 'O-006', 'O-007', 'O-008', 'O-009', 'O-010', 'O-011', 'O-012'),
    'refresh': ('O-013', 'O-014', 'O-015'),
    'timed': ('O-016', 'O-017', 'O-018', 'O-019', 'O-020', 'O-021', 'O-022', 'O-023', 'O-024', 'O-025'),
}
AGGREGATE_AS_OF = {'E-003': 'O-012', 'I-001': 'O-012', 'E-004': 'O-015',
                   'E-005': 'O-025', 'I-002': 'O-020', 'I-003': 'O-025'}


def observation_status(capture_id, as_of):
    capture = CAPTURES[capture_id]
    events = SERIES_EVENTS[capture.series]
    cutoff = AGGREGATE_AS_OF.get(as_of, as_of)
    if cutoff not in events or events.index(cutoff) < events.index(capture_id):
        return 'not acquired'
    for validation in VALIDATIONS.values():
        if validation.capture == capture_id and events.index(validation.id) <= events.index(cutoff):
            return 'accepted' if validation.accepted else 'rejected'
    return 'pending'


def artifact_properties(identity):
    """Describe typed artifacts directly; the same solver object drives all views."""
    if identity in RECOGNITIONS:
        artifact = RECOGNITIONS[identity]
        counts = [sum(value == label for row in artifact.labels for value in row) for label in ('C', 'F')]
        total = sum(map(len, artifact.labels))
        return (('Board dimensions', f'{len(artifact.labels)} rows × {len(artifact.labels[0])} columns'),
                ('Cell counts', f'{total - sum(counts)} revealed · {counts[0]} covered · {counts[1]} flag'),
                ('Confidence', f'Mean {artifact.mean_confidence:.2f} · minimum {artifact.min_confidence:.2f} · illustrative'),
                ('Predictions', 'Independent illustrative cell labels'))
    if identity in VALIDATIONS:
        artifact = VALIDATIONS[identity]
        return (('Checks', 'Cell-label confidence ≥ 0.90'), ('Rejection reason', artifact.reason),
                ('Retry', artifact.retry or 'Unavailable'))
    if identity in SOLVERS:
        artifact = SOLVERS[identity]
        probabilities = ' · '.join(f'{cell}: {probability:.0%}' if probability is not None else f'{cell}: unavailable'
                                   for cell, probability in artifact.probabilities)
        return (('Settings', artifact.mode), ('Method', artifact.method), ('Consistency', artifact.consistency),
                ('Completion', artifact.completion), ('Safe cells', ', '.join(map(str, artifact.safe)) or 'None'),
                ('Mines', ', '.join(map(str, artifact.mines)) or 'None'),
                ('Unresolved cells', ', '.join(map(str, artifact.unresolved)) or 'None'),
                ('Probabilities', probabilities),
                ('Diagnostics', f'{artifact.nodes} nodes · {artifact.search_calls} search calls · illustrative'))
    if identity in CLICKS:
        artifact = CLICKS[identity]
        return (('Actions', ' · '.join(f'{action} {cell}' for action, cell in artifact.actions)),
                ('Target cells', ' · '.join(f'row {cell[0]}, column {cell[1]}' for _, cell in artifact.actions)),
                ('Action outcome', artifact.outcome + ' · illustrative'))
    return META[identity].properties


# References name the producing records; artifacts remain in memory only.
for _id, _artifact in CAPTURES.items():
    META[_id] = replace(META[_id], inputs=_artifact.inputs, outputs=(_id,))
for _id, _artifact in RECOGNITIONS.items():
    META[_id] = replace(META[_id], inputs=(_artifact.input_image,), outputs=(_id,), properties=())
for _id, _artifact in VALIDATIONS.items():
    META[_id] = replace(META[_id], inputs=(_artifact.recognition,),
                        outputs=(_artifact.retry,) if _artifact.retry else (), properties=())
for _id, _artifact in SOLVERS.items():
    META[_id] = replace(META[_id], inputs=(_artifact.recognition, _artifact.validation), outputs=(_id,), properties=())
for _id, _artifact in CLICKS.items():
    META[_id] = replace(META[_id], inputs=tuple(filter(None, (_artifact.input_image, _artifact.source_analysis))),
                        outputs=(_id,), properties=())
