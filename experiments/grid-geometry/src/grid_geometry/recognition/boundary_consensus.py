"""Discrete boundary consensus in shared screenshot coordinates.

Only successful terminal search measurements vote. Recover one rectangle
without enumerating combinations or deciding occupancy-based acceptance.
"""
from collections import Counter
from dataclasses import dataclass
import math
from statistics import median

from .adaptive_search import SourceLattice
from .boundary_search import BoundarySearchResult
from .boundary_snap import SnappedBoundary, snap_boundary
from .lattice_consensus import LatticeConsensus


_SIDES = ("left", "right", "top", "bottom")


@dataclass(frozen=True)
class BoundaryVote:
    observation_index: int
    snapped: SnappedBoundary


@dataclass(frozen=True)
class SideConsensus:
    side: str
    votes: tuple[BoundaryVote, ...]
    mode_indices: tuple[int, ...]
    physical_position: float | None
    lattice_coordinate: float | None
    disagreement: int | None
    failed_chains: int
    duplicate_votes: int
    skipped_chains: int = 0

    @property
    def lattice_index(self):
        return self.mode_indices[0] if len(self.mode_indices) == 1 else None

    @property
    def status(self):
        if not self.votes:
            return "missing"
        return "resolved" if self.lattice_index is not None else "ambiguous"

    @property
    def vote_count(self):
        return len(self.votes)

    @property
    def mean_disagreement(self):
        return None if self.disagreement is None else self.disagreement / self.vote_count

    @property
    def agreement_fraction(self):
        if self.lattice_index is None:
            return None
        return sum(v.snapped.lattice_index == self.lattice_index for v in self.votes) / self.vote_count


@dataclass(frozen=True)
class BoundaryRectangle:
    """A candidate, not an accepted board. Both boxes are source xyxy."""
    x_indices: tuple[int, int]
    y_indices: tuple[int, int]
    lattice_box: tuple[float, float, float, float]
    physical_box: tuple[float, float, float, float]

    @property
    def columns(self):
        return self.x_indices[1] - self.x_indices[0]

    @property
    def rows(self):
        return self.y_indices[1] - self.y_indices[0]


@dataclass(frozen=True)
class BoundaryConsensusResult:
    sides: dict[str, SideConsensus]
    rectangle: BoundaryRectangle | None
    reasons: tuple[str, ...]

    @property
    def vote_count(self):
        return sum(side.vote_count for side in self.sides.values())

    @property
    def total_disagreement(self):
        if len(self.sides) != len(_SIDES) or any(s.disagreement is None for s in self.sides.values()):
            return None
        return sum(s.disagreement for s in self.sides.values())

    @property
    def mean_disagreement(self):
        total = self.total_disagreement
        return None if total is None else total / self.vote_count


def _side_consensus(side, votes, failed, duplicates, skipped):
    votes = tuple(votes)
    counts = Counter(v.snapped.lattice_index for v in votes)
    maximum = max(counts.values(), default=0)
    modes = tuple(sorted(k for k, n in counts.items() if n == maximum))
    physical = coordinate = disagreement = None
    if len(modes) == 1:
        index = modes[0]
        agreeing = [v.snapped for v in votes if v.snapped.lattice_index == index]
        physical = float(median(v.physical_position for v in agreeing))
        coordinate = agreeing[0].lattice_coordinate
        disagreement = sum(abs(v.snapped.lattice_index - index) for v in votes)
    return SideConsensus(
        side=side,
        votes=votes,
        mode_indices=modes,
        physical_position=physical,
        lattice_coordinate=coordinate,
        disagreement=disagreement,
        failed_chains=failed,
        duplicate_votes=duplicates,
        skipped_chains=skipped,
    )


def reconstruct_boundary_consensus(
    search: BoundarySearchResult,
    lattice: SourceLattice | LatticeConsensus | None,
) -> BoundaryConsensusResult:
    """Vote for each side using the unique mode of snapped source indices.

    The caller supplies a shared lattice in *source* coordinates, not a
    crop-relative or tile-input lattice. Search chains already store their
    terminal physical position in that coordinate system. Count each unique
    terminal (observation index, side) once; retain failed and early-stopped
    chain counts separately, and
    all distinct successful votes, including outliers. Never use earlier
    attempts or invent votes for missing boundaries. No vote is filtered on
    the basis of whether its tile contributed a local lattice inlier.

    A unique mode supplies the discrete edge; the median of the agreeing
    physical positions supplies the continuous edge. Ties and missing sides
    leave the rectangle unresolved. Total disagreement is unavailable when
    any side is unresolved, not implicitly zero. A rectangle is only a
    candidate: even unanimous votes do not prove correct geometry, coverage
    or termination. Occupancy and acceptance are handled separately.
    """
    if not isinstance(search, BoundarySearchResult):
        raise ValueError("expected BoundarySearchResult")
    if lattice is None:
        return BoundaryConsensusResult({}, None, ("missing_lattice",))
    if not isinstance(lattice, (SourceLattice, LatticeConsensus)):
        raise ValueError("expected source-coordinate lattice")
    if (not all(math.isfinite(v) for v in (lattice.origin_x, lattice.origin_y, lattice.pitch_x, lattice.pitch_y))
            or min(lattice.pitch_x, lattice.pitch_y) <= 0):
        raise ValueError("invalid source lattice")
    if isinstance(lattice, LatticeConsensus) and lattice.ambiguous:
        return BoundaryConsensusResult({}, None, ("ambiguous_lattice",))

    votes = {side: {} for side in _SIDES}
    failed = dict.fromkeys(_SIDES, 0)
    duplicates = dict.fromkeys(_SIDES, 0)
    skipped = dict.fromkeys(_SIDES, 0)
    for chain in search.chains:
        side = chain.side
        if side not in votes:
            raise ValueError("invalid search side")
        if not chain.recovered:
            if chain.status == "group_resolved":
                skipped[side] += 1
            else:
                failed[side] += 1
            continue
        if not chain.attempts or chain.source_position is None:
            raise ValueError("recovered chain must contain a terminal measurement")
        terminal = chain.attempts[-1]
        observation_index = terminal.observation_index
        if (not 0 <= observation_index < len(search.observations)
                or terminal.peak is None or terminal.peak.side != side
                or terminal.movement is not None):
            raise ValueError("invalid terminal boundary observation")
        origin, pitch = (
            (lattice.origin_x, lattice.pitch_x)
            if side in ("left", "right") else (lattice.origin_y, lattice.pitch_y)
        )
        snapped = snap_boundary(chain.source_position, origin=origin, pitch=pitch)
        previous = votes[side].get(observation_index)
        if previous is not None:
            if previous.snapped != snapped:
                raise ValueError("conflicting measurements for the same observation and side")
            duplicates[side] += 1
            continue
        votes[side][observation_index] = BoundaryVote(observation_index, snapped)

    sides = {
        side: _side_consensus(side, votes[side].values(), failed[side], duplicates[side], skipped[side])
        for side in _SIDES
    }
    reasons = tuple(f"{s.status}_{s.side}_boundary" for s in sides.values() if s.status != "resolved")
    if reasons:
        return BoundaryConsensusResult(sides, None, reasons)
    left, right, top, bottom = (sides[side] for side in _SIDES)
    if left.lattice_index >= right.lattice_index or top.lattice_index >= bottom.lattice_index:
        return BoundaryConsensusResult(sides, None, ("invalid_rectangle",))
    rectangle = BoundaryRectangle(
        x_indices=(left.lattice_index, right.lattice_index),
        y_indices=(top.lattice_index, bottom.lattice_index),
        lattice_box=(left.lattice_coordinate, top.lattice_coordinate, right.lattice_coordinate, bottom.lattice_coordinate),
        physical_box=(left.physical_position, top.physical_position, right.physical_position, bottom.physical_position),
    )
    return BoundaryConsensusResult(sides, rectangle, ())
