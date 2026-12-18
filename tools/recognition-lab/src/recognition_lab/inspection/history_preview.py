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
            operation('O-006', 'Capture', 'Intermediate capture · 220 ms · observation later rejected', capture=True),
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
    rect: tuple[int, int, int, int]  # x, y, width, height in base pixels
    color: tuple[int, int, int]


CAPTURES = {c.id: c for c in (
    Capture('O-006', 'play', 0, (12, 0, 48, 52), (210, 120, 65)),
    Capture('O-009', 'play', 1, (38, 26, 48, 42), (65, 165, 210)),
    Capture('O-013', 'refresh', 0, (24, 18, 55, 45), (190, 95, 110)),
    Capture('O-017', 'timed', 0, (10, 0, 52, 55), (110, 190, 110)),
    Capture('O-022', 'timed', 1, (40, 0, 50, 70), (190, 165, 70)),
)}


# Rows and columns are zero-based. Two mines are at (0, 0) and (3, 5).
BOARD = (('F','1','C','C','C','C','C'),
         ('1','1','0','C','C','C','C'),
         ('0','0','0','0','1','1','1'),
         ('0','0','0','0','1','C','1'),
         ('0','0','0','0','1','1','1'))


def board_image(revealed=0):
    image = Image.new('RGB', (112, 80), (190, 190, 190))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for row, cells in enumerate(BOARD):
        for col, value in enumerate(cells):
            if (revealed >= 1 and (row, col) == (0, 2)) or (revealed >= 2 and (row, col) == (0, 3)):
                value = '0'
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
    stage = 0 if capture.id == 'O-013' else 2 if capture.id == 'O-022' else 1
    return board_image(revealed=stage)[y:y+h, x:x+w].copy()


def applicable(capture):
    return sorted((c for c in CAPTURES.values() if c.series == capture.series and c.index <= capture.index),
                  key=lambda c: c.index)


def compose(capture):
    image = base_image()
    for item in applicable(capture):
        x, y, w, h = item.rect
        image[y:y+h, x:x+w] = patch(item)
    return image


def render(capture, mode, *, opacity=65, boundaries=True):
    """Produce preview pixels; composition uses unscaled, integer-aligned copies."""
    if mode == 'Raw capture':
        return patch(capture)
    image = compose(capture)
    x, y, w, h = capture.rect
    if mode == 'Capture focus':
        focused = image[y:y+h, x:x+w].copy()
        image = (image.astype(np.uint16) * (100 - opacity) // 100).astype(np.uint8)
        image[y:y+h, x:x+w] = focused
    elif mode == 'Capture provenance':
        # Provenance colors identify the last capture contributing each pixel.
        composite = image.copy()
        image = (image.astype(np.uint16) * 35 // 100).astype(np.uint8)
        for item in applicable(capture):
            px, py, pw, ph = item.rect
            source = composite[py:py+ph, px:px+pw].astype(np.uint16)
            tint = np.asarray(item.color, dtype=np.uint16)
            image[py:py+ph, px:px+pw] = ((source + tint) // 2).astype(np.uint8)
    elif mode != 'Composite image':
        raise ValueError(mode)
    if boundaries:
        for item in applicable(capture):
            px, py, pw, ph = item.rect
            color = (255, 255, 255) if item.id == capture.id else (255, 210, 0)
            image[py, px:px+pw] = color
            image[py+ph-1, px:px+pw] = color
            image[py:py+ph, px] = color
            image[py:py+ph, px+pw-1] = color
    return image


@dataclass(frozen=True)
class Metadata:
    outcome: str = 'Unavailable'
    duration: str = 'Unavailable'
    image: str | None = None  # IMG-001 or capture ID
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    solver: str | None = None
    properties: tuple[tuple[str, str], ...] = ()


# Explicit relationships do not depend on names, tree position, or displayed text.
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


RECOGNITION = (('Board dimensions', '5 rows × 7 columns'), ('Cell counts', '24 revealed · 10 covered · 1 flag (before clicks)'),
               ('Confidence', 'Mean 0.97 · minimum 0.91 · illustrative'))
VALIDATION_OK = (('Checks', 'Dimensions and labels consistent'), ('Rejection reason', 'None'), ('Retry', 'Unavailable'))
SOLVER = (('Settings', 'Local probability · total mines unavailable · budget 10,000 nodes'),
          ('Method', 'Illustrative probability'), ('Consistency', 'Consistent'), ('Completion', 'Complete'),
          ('Safe cells', '(0, 3)'), ('Mines', '(3, 5)'), ('Unresolved cells', '(0, 6)'),
          ('Probabilities', '(0, 3): 0% · (3, 5): 100% · (0, 6): 20%'),
          ('Diagnostics', '42 nodes · 3 search calls · illustrative'))
for identity, image, outcome, duration in (
    ('O-001', 'IMG-001', 'Completed', '800 ms'), ('O-003', 'IMG-001', 'Completed', '750 ms'),
    ('O-007', 'O-006', 'Completed', '250 ms'), ('O-010', 'O-009', 'Completed', '260 ms'),
    ('O-014', 'O-013', 'Completed', '700 ms'), ('O-018', 'O-017', 'Completed', '700 ms'),
    ('O-023', 'O-022', 'Completed', '700 ms')):
    counts = '24 revealed · 10 covered · 1 flag' if image in ('IMG-001', 'O-013') else ('26 revealed · 8 covered · 1 flag' if image == 'O-022' else '25 revealed · 9 covered · 1 flag')
    _meta(identity, outcome, duration, image, (image,), (f'REC-{identity}',), properties=(RECOGNITION[0], ('Cell counts', counts), (('Confidence', 'Mean 0.93 · minimum 0.40 · illustrative') if identity in ('O-007', 'O-014') else RECOGNITION[2])))
for identity, image, source, duration in (
    ('O-002', 'IMG-001', 'O-001', '40 ms'), ('O-004', 'IMG-001', 'O-003', '40 ms'),
    ('O-011', 'O-009', 'O-010', '40 ms'), ('O-019', 'O-017', 'O-018', '100 ms'),
    ('O-024', 'O-022', 'O-023', '100 ms')):
    _meta(identity, 'Accepted', duration, image, (source,), (), properties=VALIDATION_OK)
_meta('O-008', 'Rejected', '40 ms', 'O-006', ('O-007',), ('O-009',), properties=(('Checks', 'Cell-label confidence ≥ 0.90'), ('Rejection reason', 'One observation below threshold'), ('Retry', 'O-009')))
_meta('O-015', 'Rejected', '150 ms', 'O-013', ('O-014',), (), properties=(('Checks', 'Cell-label confidence ≥ 0.90'), ('Rejection reason', 'One observation below threshold'), ('Retry', 'Unavailable')))
for identity, image, validation, duration in (('O-012', 'O-009', 'O-011', '130 ms'), ('O-020', 'O-017', 'O-019', '200 ms')):
    _meta(identity, 'Completed', duration, image, (validation,), (f'SOL-{identity}',), identity, SOLVER)
_meta('O-025', 'Cancelled', '400 ms', None, ('O-024',), (), properties=(('Analysis', 'Unavailable · cancelled'),))
for identity, image, duration in (('O-005', 'IMG-001', '40 ms'), ('O-016', 'IMG-001', '100 ms'), ('O-021', 'O-017', '100 ms')):
    _meta(identity, 'Completed', duration, image, (), (), properties=(('Actions', 'Reveal (0, 3)' if identity == 'O-021' else 'Reveal (0, 2)'), ('Target cells', 'row 0, column 3' if identity == 'O-021' else 'row 0, column 2'), ('Action outcome', 'Completed · illustrative')))
for identity, capture in CAPTURES.items():
    duration = {'O-006':'220 ms', 'O-009':'220 ms', 'O-013':'250 ms', 'O-017':'300 ms', 'O-022':'300 ms'}[identity]
    x, y, w, h = capture.rect
    _meta(identity, 'Completed', duration, identity, ('IMG-001',), (identity,), properties=(
        ('Capture dimensions', f'{w} × {h} px'), ('Region', f'x={x}, y={y}, width={w}, height={h}'),
        ('Provenance', f'{capture.series} · capture {capture.index + 1} · synthetic'),
        ('Observation', 'Rejected by O-008' if identity == 'O-006' else 'Illustrative')))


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
