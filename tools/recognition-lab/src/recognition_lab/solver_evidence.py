"""Published solver evidence and its effective settings."""
from dataclasses import dataclass

from minesweeper.solver.analysis import AnalysisMode, BoardAnalysis
from minesweeper.solver.board import Board

from .recognition.results import CellEvidence


@dataclass(frozen=True)
class SolverSettings:
    mode: AnalysisMode = AnalysisMode.AUTO
    total_mines: int | None = None
    node_budget: int | None = 10_000


@dataclass(frozen=True, eq=False)
class SolverEvidence:
    """The solver's original immutable input and output, bound to its request."""
    logical_board: Board
    analysis: BoardAnalysis
    cell: CellEvidence | None
    settings: SolverSettings
