"""Per-grid solver analysis lifecycle, independent of widgets and threads."""
from dataclasses import dataclass, field, replace
from time import perf_counter

from minesweeper.solver.analysis import BoardAnalysis, analyze_board
from minesweeper.solver.board import Board

from .recognition.mine_count import established_count
from .recognition.results import CellEvidence
from .recognition.trace import ExecutionTrace, trace_scope, traced_job
from .solver_adapter import board_from_recognition
from .solver_evidence import GlobalMineCount, SolverEvidence, SolverSettings


@dataclass(frozen=True, eq=False)
class SolverRequest:
    identity: object
    recognition: object
    generation: int
    revision: int
    cell_version: int
    settings: SolverSettings
    mine_count: GlobalMineCount
    cell_evidence: CellEvidence | None = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "cell_evidence", getattr(self.recognition, "evidence", None))


@dataclass(frozen=True)
class SolverResult:
    request: SolverRequest
    analysis: BoardAnalysis
    duration_ms: float
    execution_trace: ExecutionTrace | None = None
    logical_board: Board | None = None
    evidence: SolverEvidence | None = None


@traced_job('Solver analysis', lambda result, trace: replace(result, execution_trace=trace))
def _analyze_request(request: SolverRequest, board_holder=None) -> SolverResult:
    start = perf_counter()
    with trace_scope('Logical board conversion'):
        cell = request.cell_evidence
        board = board_from_recognition(cell.board if cell is not None else request.recognition.board,
                                       request.mine_count.total)
        if board_holder is not None:
            board_holder.append(board)
    analysis = analyze_board(board, node_budget=request.settings.node_budget,
                             mode=request.settings.mode, scope=trace_scope)
    return SolverResult(request, analysis, (perf_counter() - start) * 1000, logical_board=board,
                        evidence=SolverEvidence(board, analysis, request.cell_evidence, request.settings,
                                                request.mine_count))


def describe_analysis(result: SolverResult) -> str:
    analysis = result.analysis
    consistency = {'consistent': 'proven consistent', 'unknown': 'consistency unknown',
                   'contradictory': 'contradiction proven'}[analysis.consistency.value]
    completion = {'complete': 'complete', 'budget_exhausted': 'budget exhausted',
                  'contradictory': 'contradictory'}[analysis.status.value]
    return (f'{len(analysis.safe)} safe · {len(analysis.mines)} mines · '
            f'{len(analysis.unresolved)} unresolved\n'
            f'Method: {analysis.method.value.replace("_", " ")} · {completion} · {consistency}\n'
            f'{result.duration_ms:.1f} ms · {analysis.nodes} nodes · {analysis.search_calls} searches')


class SolverController:
    """Dispatch analysis through the shared worker and guard every publication."""
    def __init__(self, session, operations, *, settings, capture_in_progress, changed, warn, log_event, history=None, record_result=None):
        self.session = session
        self.history = history
        self.record_result = record_result
        self.operations = operations
        self.settings = settings
        self.capture_in_progress = capture_in_progress
        self.changed = changed
        self.warn = warn
        self.log_event = log_event
        self.revision = 0
        self._results = {}
        self._request = None

    def _record_history(self, method, *args):
        if self.history is not None:
            try:
                getattr(self.history, method)(*args)
            except Exception as exc:
                self.log_event('error', 'history', f'Solver recording failed: {type(exc).__name__}: {exc}', None)

    def settings_changed(self):
        self.revision += 1
        self._results.clear()
        self.changed()

    def _mine_count(self, recognition, settings):
        if not settings.use_global_mine_count:
            return GlobalMineCount('Global mine-count input disabled.')
        return established_count(self.session.selection, self.session.frame, recognition)

    def make_request(self, identity, recognition):
        settings = self.settings()
        return SolverRequest(identity, recognition, self.session.generation, self.revision,
                             self.session.selection.cell_version(identity), settings,
                             self._mine_count(recognition, settings))

    def _current(self, request):
        return (request is not None and self.session.generation == request.generation
                and self.revision == request.revision and self.settings() == request.settings
                and self.session.selection.cell_version(request.identity) == request.cell_version
                and self.session.selection.cell_result_for(request.identity) is request.recognition
                and self._mine_count(request.recognition, request.settings) == request.mine_count)

    def result_for(self, identity):
        value = self._results.get(identity)
        if value is not None and self._current(value.request):
            return value
        self._results.pop(identity, None)
        return None

    def results(self):
        """Currently eligible results in grid order, independent of selection."""
        return tuple((identity, self._results[identity]) for identity in sorted(self._results, key=lambda key: key.index)
                     if self._current(self._results[identity].request))

    @property
    def current_result(self):
        return self.result_for(self.session.selection.geometry_id())

    @property
    def status(self):
        for identity in tuple(self._results):
            self.result_for(identity)
        value = self.current_result
        if value is not None:
            return describe_analysis(value)
        if self._request is not None and self._current(self._request) and (
                self.session.selection.geometry_id() == self._request.identity):
            return 'Analyzing board…'
        return 'No current solver analysis for the selected grid.'

    def prerequisites(self):
        if self.operations.active or self.capture_in_progress():
            return ['the current operation to finish']
        recognition = self.session.selection.cell_result
        if recognition is None:
            return ['a selected grid with current cell recognition']
        valid = recognition.board.extraction_valid
        if not valid.size or not valid.all():
            return ['valid extraction for every cell']
        return []

    def run(self):
        errors = self.prerequisites()
        if errors:
            self.warn('Analyze board', 'Requires: ' + ', '.join(errors))
            return
        selection = self.session.selection
        request = self.make_request(selection.geometry_id(), selection.cell_result)
        self._request = request
        self._results.pop(request.identity, None)
        board_holder = []
        self._record_history('started', request, board_holder,
                             request.cell_evidence.source if request.cell_evidence else self.session.frame)
        self.changed()

        def action():
            return _analyze_request(request, board_holder)

        def completed(value):
            if value.request is not request or not self._current(request):
                self.log_event('info', 'solver analysis', 'Obsolete completion ignored', self.operations.current_job)
                self._record_history('discarded', value.execution_trace)
                return
            self._results[request.identity] = value
            self._record_history('succeeded', value)
            if self.record_result is not None:
                self.record_result(self.operations.current_job, 'solver', value)
            self.changed()

        self.operations.start_worker(action, completed, operation='solver analysis')

    def handle_failure(self, operation, error, details, *, cancelled=False):
        if operation.label != 'solver analysis':
            return False
        if cancelled:
            self._record_history('cancelled', error)
        else:
            self._record_history('failed', error)
        if not self._current(self._request):
            self.log_event('warning', operation.label, f'Obsolete failure ignored: {details}', operation.job)
            return True
        self._request = None
        self.changed()
        self.log_event('error', operation.label, details, operation.job)
        self.warn('Solver analysis failed', error)
        return True

    def operation_finished(self):
        self._record_history('finished')
        self._request = None
