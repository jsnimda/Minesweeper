"""Published solver evidence and its effective settings."""
from dataclasses import dataclass

from minesweeper.solver.analysis import AnalysisMode, BoardAnalysis
from minesweeper.solver.board import Board

from .recognition.results import CellEvidence
from .recognition.mine_count import GlobalMineCount


@dataclass(frozen=True)
class SolverSettings:
    mode: AnalysisMode = AnalysisMode.AUTO
    use_global_mine_count: bool = True
    node_budget: int | None = 10_000


@dataclass(frozen=True, eq=False)
class SolverEvidence:
    """The solver's original immutable input and output, bound to its request."""
    logical_board: Board
    analysis: BoardAnalysis
    cell: CellEvidence | None
    settings: SolverSettings
    mine_count: GlobalMineCount
