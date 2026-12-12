"""Read-only boundary diagnostics from the original compact recognition result.

Attempts and consensus are authoritative; an unsearched channel's peak is a
CPU diagnostic only. No model, alternate search, or acceptance logic is run.
"""
from dataclasses import dataclass

import numpy as np

from grid_geometry.recognition.boundary_snap import extract_projected_boundary_peak
from grid_geometry.recognition.occupancy_evidence import CLOSE_EDGE, MOVEMENT_SIDES
from grid_geometry.recognition.observation_planning import known_rectangle
from .observation_view import canvas_bounds

SIDES = MOVEMENT_SIDES


@dataclass(frozen=True)
class BoundaryContext:
    compact: object
    leaf_kind: str | None
    leaf_index: int | None
    leaf: object | None

    @property
    def search(self):
        return self.compact.boundary_search

    def chains(self, side):
        return () if self.search is None else tuple(
            (i, chain) for i, chain in enumerate(self.search.chains) if chain.side == side)

    def side_consensus(self, side):
        validation = self.compact.validation
        return None if validation is None else validation.consensus.sides.get(side)


def boundary_context(snapshot, identity):
    if snapshot is None or snapshot.node(identity) is None:
        return None
    grid = snapshot.grid(identity)
    compact = None if grid is None else grid.compact_result
    if compact is None:
        return None
    kind = identity.kind if identity.kind in ('trial', 'observation') else None
    leaf = snapshot.resolve(identity) if kind else None
    if compact.boundary_search is None and kind != 'trial':
        return None
    return BoundaryContext(compact, kind, identity.subindex if kind else None, leaf)


@dataclass(frozen=True)
class BoundaryDiagnostic:
    side: str
    tile: object
    prediction: object | None
    observation_index: int | None
    chain: object | None
    attempt_index: int | None
    attempt: object | None
    positions: np.ndarray
    source_positions: np.ndarray
    projection: np.ndarray | None
    eligible: np.ndarray
    winners: np.ndarray
    recomputed_peak: object | None
    vote: object | None
    consensus: object | None

    @property
    def peak(self):
        # Never replace a stored None with a diagnostic measurement.
        return self.attempt.peak if self.attempt is not None else self.recomputed_peak

    @property
    def peak_source(self):
        if self.peak is None:
            return None
        axis = 0 if self.side in ('left', 'right') else 1
        point = [0., 0.]; point[axis] = self.peak.physical_position
        return float(self.tile.input_to_screen(point)[axis])

    @property
    def peak_status(self):
        if self.projection is None:
            return 'No prediction'
        if not self.eligible.any():
            return 'No sample has at least two supporting pixels'
        if self.recomputed_peak is None:
            return 'Ambiguous strongest response (tie or unequal known support)'
        return 'Peak recovered by extractor (not necessarily a terminal vote)'


def build_boundary_diagnostic(context, side, *, chain_index=None, attempt_index=None):
    """Select a stored chain attempt or the selected tree leaf's directional channel."""
    if context is None or side not in SIDES:
        raise ValueError('No retained boundary evidence for this selection')
    chain = attempt = None
    observation_index = None
    if chain_index is not None:
        chains = dict(context.chains(side))
        if chain_index not in chains:
            raise ValueError('Chain is unavailable for this side')
        chain = chains[chain_index]
        if attempt_index is None or not 0 <= attempt_index < len(chain.attempts):
            raise ValueError('Attempt is unavailable for this chain')
        attempt = chain.attempts[attempt_index]
        observation_index = attempt.observation_index
        leaf = context.search.observations[observation_index]
        tile, prediction = leaf.prepared, leaf.compact_prediction
    else:
        if context.leaf_kind is None:
            raise ValueError('Select a trial, observation or chain attempt')
        leaf = context.leaf
        tile = leaf.prepared
        if context.leaf_kind == 'trial':
            prediction = leaf.observation.compact_prediction
        else:
            prediction = leaf.compact_prediction
            observation_index = context.leaf_index
    axis = 0 if side in ('left', 'right') else 1
    positions = np.arange(tile.image.size[axis], dtype=float) + .5
    points = np.zeros((len(positions), 2)); points[:, axis] = positions
    source_positions = tile.input_to_screen(points)[:, axis]
    projection = None
    eligible = np.zeros(len(positions), dtype=bool)
    winners = np.empty(0, dtype=int)
    peak = None
    if prediction is not None:
        projection = np.asarray(prediction.boundaries[SIDES.index(side)])
        # The same production extractor preserves exact mask comparisons,
        # tie handling, and subpixel interpolation. The mask must not be
        # replaced with equal per-axis counts.
        peak = extract_projected_boundary_peak(projection, side, known_mask=tile.known_mask)
        eligible = projection[2] >= 2
        if eligible.any():
            winners = np.flatnonzero(eligible & (projection[0] == projection[0, eligible].max()))
    consensus = context.side_consensus(side)
    # Only actual stored terminal votes; never snap a nonterminal peak.
    vote = None if consensus is None or observation_index is None else next(
        (v for v in consensus.votes if v.observation_index == observation_index), None)
    return BoundaryDiagnostic(side, tile, prediction, observation_index, chain, attempt_index,
                              attempt, positions, source_positions, projection, eligible, winners,
                              peak, vote, consensus)


@dataclass(frozen=True)
class BoundaryOverlay:
    # All coordinates are screenshot pixels. No diagnostic viewport transform.
    boxes: tuple  # (xyxy, selected)
    lines: tuple  # (xyxy segment, kind)


def _side_line(side, coordinate, bounds):
    if side in ('left', 'right'):
        return (coordinate, bounds[1], coordinate, bounds[3])
    return (bounds[0], coordinate, bounds[2], coordinate)


def source_overlay(context, data):
    """Show the actual inspected chain and stored side votes, not inferred moves.

    Reference lines span known tangential coverage; the consensus line is not
    a board extent. The main viewer clips off-screen coordinates naturally.
    """
    if context is None or data is None:
        return BoundaryOverlay((), ())
    boxes, lines = [], []
    if data.chain is not None:
        for i, attempt in enumerate(data.chain.attempts):
            tile = context.search.observations[attempt.observation_index].prepared
            boxes.append((canvas_bounds(tile), i == data.attempt_index))
    else:
        boxes.append((canvas_bounds(data.tile), True))
    known = known_rectangle(data.tile.known_mask)
    if data.peak_source is not None and known is not None:
        bounds = tuple(map(float, data.tile.input_to_screen(known)))
        lines.append((_side_line(data.side, data.peak_source, bounds),
                      'stored_peak' if data.attempt is not None else 'diagnostic_peak'))
    spans = []
    if data.consensus is not None and context.search is not None:
        for vote in data.consensus.votes:
            tile = context.search.observations[vote.observation_index].prepared
            known = known_rectangle(tile.known_mask)
            if known is None:
                continue
            bounds = tuple(map(float, tile.input_to_screen(known)))
            spans.append(bounds)
            lines.append((_side_line(data.side, vote.snapped.lattice_coordinate, bounds), 'vote'))
        if spans and data.consensus.lattice_coordinate is not None:
            bounds = (min(b[0] for b in spans), min(b[1] for b in spans),
                      max(b[2] for b in spans), max(b[3] for b in spans))
            lines.append((_side_line(data.side, data.consensus.lattice_coordinate, bounds), 'consensus'))
    return BoundaryOverlay(tuple(boxes), tuple(lines))


def describe_boundary(context, side, data):
    """Text report retains raw statuses and separates stored from recomputed facts."""
    compact = context.compact
    lines = [f'Geometry: {compact.status}; reasons: {", ".join(compact.reasons) or "none"}',
             f'{side.title()} side · stored chains: {len(context.chains(side))}']
    for index, chain in context.chains(side):
        terminal = '—' if chain.source_position is None else f'{chain.source_position:.7g} screenshot px'
        lines.append(f'Chain {index} · initial obs {chain.initial_index}: {chain.status}; terminal position {terminal}')
        for i, attempt in enumerate(chain.attempts):
            peak = 'none' if attempt.peak is None else f'{attempt.peak.physical_position:.7g} input px'
            lines.append(f'  Attempt {i} · obs {attempt.observation_index}: peak {peak}; '
                         f'request {attempt.movement or "none"}; scheduled {attempt.group_movement or "none"}')
    if data is not None:
        lines.append('\nSelected channel · ' + ('stored attempt' if data.attempt is not None else 'diagnostic extraction only'))
        lines.append(f'Canvas bounds (screenshot px): {canvas_bounds(data.tile)}')
        lines.append(f'Known pixels: {int(data.tile.known_mask.sum())} / {data.tile.known_mask.size}')
        lines.append('Extractor: ' + data.peak_status)
        if data.peak is not None:
            p = data.peak
            lines.append(f'Peak: {p.physical_position:.7g} input px → {data.peak_source:.7g} screenshot px; '
                         f'response {p.response:.7g}; observed {p.observed_pixels}; support {p.supporting_pixels}')
        elif data.attempt is not None:
            lines.append('Stored peak: none')
        if data.attempt is not None and data.attempt.peak != data.recomputed_peak:
            lines.append('Diagnostic extraction differs from stored peak; stored decision remains authoritative.')
        if data.prediction is not None:
            stats = data.prediction.occupancy_statistics
            lines.append('Stored occupancy means (whole known rectangle and its 10% side strips): ' +
                         '; '.join(f'{key} {float(value):.6g}' for key, value in zip(('whole', *SIDES), stats)))
            lines.append(f'Edge proximity uses {CLOSE_EDGE:.0%} of full input axis; occupancy movement threshold 0.5.')
        if data.projection is not None:
            lines.append(f'Eligible samples: {int(data.eligible.sum())}; exact strongest eligible ties: {len(data.winners)}')
            order = sorted(np.flatnonzero(data.eligible), key=lambda i: (-data.projection[0, i], i))[:12]
            lines.append('Highest eligible sampled responses (not independent local maxima):')
            for i in order:
                r, n, s = data.projection[:, i]
                lines.append(f'  {data.positions[i]:.1f} input px: response {r:.7g}; observed {int(n)}; support {int(s)}'
                             + (' · strongest' if i in data.winners else ''))
        if data.vote is not None:
            vote = data.vote.snapped
            lines.append(f'Observation has a stored terminal vote for this side: index {vote.lattice_index}, '
                         f'position {vote.physical_position:.7g}, snapped {vote.lattice_coordinate:.7g} screenshot px; '
                         f'residual {vote.residual_cells:.6g} cells')
        else:
            lines.append('No stored terminal vote for this observation and side.')
    consensus = context.side_consensus(side)
    lines.append('\nStored consensus (unique terminal observation/side votes):')
    if consensus is None:
        validation = compact.validation
        lines.append('Unavailable' + ('' if validation is None else ': ' + ', '.join(validation.consensus.reasons)))
    else:
        lines.append(f'{consensus.status}; modes {consensus.mode_indices}; disagreement {consensus.disagreement}; '
                     f'failed {consensus.failed_chains}; skipped {consensus.skipped_chains}; duplicates {consensus.duplicate_votes}')
        lines.append(f'Physical consensus {consensus.physical_position}; lattice coordinate {consensus.lattice_coordinate} screenshot px')
        for vote in consensus.votes:
            v = vote.snapped
            lines.append(f'Obs {vote.observation_index}: physical {v.physical_position:.7g}; index {v.lattice_index}; '
                         f'snapped {v.lattice_coordinate:.7g} screenshot px; residual {v.residual_cells:.6g} cells'
                         + (' · outlier' if consensus.lattice_index is not None and v.lattice_index != consensus.lattice_index else ''))
    validation = compact.validation
    if validation is not None:
        lines.append(f'\nValidation accepted: {validation.accepted}; total disagreement: {validation.consensus.total_disagreement}; '
                     f'reasons: {", ".join(validation.reasons) or "none"}')
    return '\n'.join(lines)
