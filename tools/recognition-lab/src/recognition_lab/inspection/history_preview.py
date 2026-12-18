"""Deterministic, in-memory illustrative records and exact pixel composition."""
from dataclasses import dataclass
from enum import Enum

import numpy as np


class ArtifactType(Enum):
    NONE = 'none'
    REGIONAL_CAPTURE = 'regional_capture'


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
            operation('O-012', 'Solver analysis', 'Completed · 130 ms'))),)),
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


@dataclass(frozen=True)
class Capture:
    id: str
    series: str
    index: int
    rect: tuple[int, int, int, int]  # x, y, width, height in base pixels
    color: tuple[int, int, int]


CAPTURES = {c.id: c for c in (
    Capture('O-006', 'play', 0, (12, 12, 48, 40), (210, 120, 65)),
    Capture('O-009', 'play', 1, (38, 26, 48, 42), (65, 165, 210)),
    Capture('O-013', 'refresh', 0, (24, 18, 55, 45), (190, 95, 110)),
    Capture('O-017', 'timed', 0, (10, 15, 52, 40), (110, 190, 110)),
    Capture('O-022', 'timed', 1, (40, 30, 50, 40), (190, 165, 70)),
)}


def base_image():
    y, x = np.indices((80, 112))
    image = np.empty((80, 112, 3), dtype=np.uint8)
    image[:] = (75, 85, 95)
    image[(x % 16 == 0) | (y % 16 == 0)] = (130, 140, 150)
    return image


def patch(capture):
    _, _, w, h = capture.rect
    y, x = np.indices((h, w))
    pixels = np.empty((h, w, 3), dtype=np.uint8)
    pixels[:] = capture.color
    pixels[(x % 16 == 0) | (y % 16 == 0)] = (235, 235, 235)
    return pixels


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
