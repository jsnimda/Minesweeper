"""CPU-only inspection of retained phase evidence; never changes recognition.

Frequency candidates are recomputed with the recognizer's existing numerical
helpers and defaults. They are not an execution trace of the original fit.
"""
from dataclasses import dataclass
import math

import numpy as np
from PIL import ImageDraw

from grid_geometry.recognition.frequency import LatticeSettings, frequency_candidates, _proposals
from grid_geometry.recognition.global_phase import _candidates, _select_pair


@dataclass(frozen=True)
class AxisDiagnostic:
    signal: np.ndarray
    support: np.ndarray
    positions: np.ndarray
    frequencies: np.ndarray
    spectrum: np.ndarray
    proposals: np.ndarray
    candidates: tuple
    eligible: tuple
    scale: float
    offset: float  # screenshot position of the first sample's leading edge
    space: str

    def source_positions(self):
        return self.offset + (np.arange(len(self.signal)) + .5) / self.scale


@dataclass(frozen=True)
class PhaseDiagnostic:
    axes: tuple[AxisDiagnostic, AxisDiagnostic]
    title: str
    scope: str
    stored_lattice: object | None
    diagnostic_pair: tuple | None
    pair_reason: str | None
    method: str
    reasons: tuple
    observations: tuple = ()
    checks: tuple = ()
    tile: object | None = None


def axis_diagnostic(signal, support, *, scale=1., offset=0., global_space=False,
                    settings=LatticeSettings()):
    """Plot the same weighted, zero-padded FFT used for frequency proposals."""
    signal = np.asarray(signal, dtype=np.complex128)
    support = np.asarray(support, dtype=np.float64)
    if (signal.ndim != 1 or signal.shape != support.shape or not np.isfinite(signal).all()
            or not np.isfinite(support).all() or np.any(support < 0)
            or not math.isfinite(scale) or scale <= 0 or not math.isfinite(offset)):
        raise ValueError('Invalid retained phase evidence or transform')
    positions = np.arange(len(signal), dtype=float) + .5
    if global_space:
        positions = offset + positions / scale
    frequencies = spectrum = proposals = np.empty(0)
    candidates = eligible = ()
    if signal.size:
        # This display-only spectrum mirrors _proposals' exact weighting and
        # padding. Peak selection/refinement itself uses the production helpers.
        fft_size = 1 << (max(256, len(signal) * 4) - 1).bit_length()
        bins = np.fft.fftfreq(fft_size)
        valid = (bins >= 1/settings.max_pitch) & (bins <= 1/settings.min_pitch)
        frequencies = bins[valid]
        spectrum = np.abs(np.fft.fft(signal * support, n=fft_size))[valid]
        if np.any(support > 0) and np.any(np.abs(signal) > 0):
            proposals = _proposals(signal, support, settings.min_pitch, settings.max_pitch,
                                   settings.frequency_limit, interpolate=True)[0]
            candidates = tuple(frequency_candidates(signal, support, min_pitch=settings.min_pitch,
                               max_pitch=settings.max_pitch, limit=settings.frequency_limit,
                               refinement='interpolated'))
            eligible = tuple(_candidates(signal, support, settings))
    return AxisDiagnostic(signal, support, positions, frequencies, spectrum, proposals,
                          candidates, eligible, scale, offset,
                          'Screenshot px' if global_space else 'Model-input px')


def available_scopes(snapshot, identity):
    if snapshot is None or snapshot.node(identity) is None:
        return ()
    grid = snapshot.grid(identity)
    compact = None if grid is None else grid.compact_result
    if compact is None:
        return ()
    scopes = []
    if identity.kind == 'trial':
        scopes.append('Local')
    elif identity.kind == 'observation' and snapshot.resolve(identity).compact_prediction is not None:
        scopes.append('Local')
    evidence = getattr(compact, 'lattice_evidence', None)
    phase = None if evidence is None else evidence.global_phase
    if phase is not None and phase.signals is not None and evidence.observations:
        scopes.append('Global')
    return tuple(scopes)


def build_diagnostic(snapshot, identity, scope):
    if scope not in available_scopes(snapshot, identity):
        raise ValueError('No retained phase evidence for this selection and scope')
    compact = snapshot.grid(identity).compact_result
    if scope == 'Local':
        leaf = snapshot.resolve(identity)
        tile = leaf.prepared
        trial = identity.kind == 'trial'
        projection = leaf.observation.phase if trial else leaf.compact_prediction.phase
        offset = tile.input_to_screen((0, 0))
        scale = (tile.crop_transform.scale_x, tile.crop_transform.scale_y)
        axes = tuple(axis_diagnostic(signal, support, scale=s, offset=o)
                     for signal, support, s, o in zip((projection.x, projection.y),
                     (projection.x_support, projection.y_support), scale, offset))
        stored = leaf.observation.lattice if trial else compact.final_lattice
        method = 'Stored preliminary fit' if trial else 'Stored final global lattice (not a local fit)'
        reasons = leaf.reasons if trial else compact.reasons
        title = f'{"Trial" if trial else "Observation"} {identity.subindex}'
        observations = checks = ()
    else:
        evidence = compact.lattice_evidence
        phase = evidence.global_phase
        reference = evidence.observations[0]
        scale = reference.scale
        axes = tuple(axis_diagnostic(combined.signal, combined.support, scale=s,
                     offset=o + combined.start/s, global_space=True)
                     for combined, s, o in zip(phase.signals, scale, reference.source_offset))
        stored = phase.lattice
        method, reasons = phase.method, phase.reasons
        observations, checks = evidence.observations, phase.checks
        title = f'Grid {identity.index + 1} · combined phase' if identity.kind != 'detection' else 'Selected grid · combined phase'
        tile = None
    pair, reason = _select_pair([axis.eligible for axis in axes], scale, LatticeSettings())
    return PhaseDiagnostic(axes, title, scope, stored, pair, reason, method, reasons,
                           observations, checks, tile)


def stored_frequency(data, axis):
    """Stored source lattice frequency in the FFT's working raster units."""
    lattice = data.stored_lattice
    if lattice is None:
        return None
    pitch = (lattice.pitch_x, lattice.pitch_y)[axis] * data.axes[axis].scale
    return 1 / pitch if pitch > 0 else None


def observation_series(data, index, axis):
    """Original observation samples in screenshot coordinates, not re-aligned data."""
    observation = data.observations[index]
    projection = observation.projection
    signal, support = ((projection.x, projection.x_support), (projection.y, projection.y_support))[axis]
    positions = observation.source_offset[axis] + (np.arange(len(signal)) + .5) / observation.scale[axis]
    return positions, signal, support


def lattice_preview(data):
    """Illustrative periodic lines in the actual retained model input, not extent."""
    tile = data.tile
    lattice = data.stored_lattice
    if tile is None:
        return None
    image = tile.image.copy()
    if lattice is None:
        return image
    origin = tile.screen_to_input((lattice.origin_x, lattice.origin_y))
    pitch = tile.pitch_to_input((lattice.pitch_x, lattice.pitch_y))
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for axis, length in enumerate((width, height)):
        p = float(pitch[axis])
        if not math.isfinite(p) or p < 1 or not math.isfinite(origin[axis]):
            continue
        for position in np.arange(float(origin[axis]) % p, length, p):
            # Pixel rounding is presentation only; plots and stored geometry
            # retain the original floating-point coordinates.
            edge = round(float(position))
            if 0 <= edge < length:
                line = (edge, 0, edge, height-1) if axis == 0 else (0, edge, width-1, edge)
                draw.line(line, fill=(40, 230, 130), width=1)
    return image
