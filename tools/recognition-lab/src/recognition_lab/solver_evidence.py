"""Published solver evidence and its effective settings."""
from dataclasses import dataclass

from minesweeper.solver.analysis import AnalysisMode, BoardAnalysis
from minesweeper.solver.board import Board

from .recognition.results import CellEvidence, NumericEvidence


@dataclass(frozen=True)
class SolverSettings:
    mode: AnalysisMode = AnalysisMode.AUTO
    use_global_mine_count: bool = True
    node_budget: int | None = 10_000


@dataclass(frozen=True)
class GlobalMineCount:
    reason: str | None
    numeric: NumericEvidence | None = None
    placed_flags: int | None = None
    total: int | None = None

    @property
    def counter(self):
        return self.numeric.value if self.numeric is not None else None


@dataclass(frozen=True, eq=False)
class SolverEvidence:
    """The solver's original immutable input and output, bound to its request."""
    logical_board: Board
    analysis: BoardAnalysis
    cell: CellEvidence | None
    settings: SolverSettings
    mine_count: GlobalMineCount
