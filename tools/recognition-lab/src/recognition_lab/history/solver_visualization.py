"""Prepare a read-only solver overlay from explicit execution inputs."""
from dataclasses import dataclass
from types import SimpleNamespace

from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, Consistency

from ..execution import Lifecycle
from ..gameplay import GameplayPlan
from ..solver_evidence import SolverEvidence
from .resolution import IMAGE_TYPES
from .visualization import standalone_solver


@dataclass(frozen=True)
class HistoricalSolver:
    detection_index: int
    cell_artifact: object
    evidence: SolverEvidence

    @property
    def analysis(self):
        return self.evidence.analysis

    @property
    def request(self):
        return SimpleNamespace(recognition=self.evidence.cell)

    @property
    def has_probability_labels(self):
        return (self.analysis.method in (AnalysisMethod.LOCAL_PROBABILITY, AnalysisMethod.GLOBAL_PROBABILITY)
                and any(value is not None for _, value in self.analysis.probabilities or ()))

    @property
    def drawable(self):
        return (self.analysis.status != AnalysisStatus.CONTRADICTORY
                and self.analysis.consistency != Consistency.CONTRADICTORY)


def prepare_solver(repository, state, result, observation, recognition, evidence, *, gameplay=False):
    if (observation is None or not observation.available or result is None
            or not isinstance(evidence, SolverEvidence) or evidence.cell is None):
        return None
    producer = repository.store.artifact_producer(result.reference.id)
    if not gameplay and (not standalone_solver(state.record) or producer != state.record):
        return None
    binding = repository.solver_sources(result.reference.id)
    if binding is None:
        return None
    _, cell_id = binding
    if cell_id is None:
        return None
    source_id, detection_id, geometry_id = repository.cell_sources(cell_id)
    if (source_id != observation.reference.id or detection_id != recognition.detection_artifact
            or geometry_id != recognition.geometry_artifact
            or not any(identity == cell_id and cell is evidence.cell
                       for identity, cell in recognition.cell_results)):
        return None
    if not gameplay:
        inputs = repository.store.input_artifacts(producer.id)
        for kinds, expected in ((IMAGE_TYPES, source_id), (('recognition_detection',), detection_id),
                                (('recognition_geometry',), geometry_id), (('recognition_cells',), cell_id)):
            if tuple(item.id for item in inputs if item.artifact_type in kinds) != (expected,):
                return None
    index = evidence.cell.detection_index
    if index not in recognition.board_indices:
        return None
    return HistoricalSolver(index, cell_id, evidence)


def historical_action_plan(repository, state, evidence, solver_artifact_id, observation_id):
    """Return an exact recorded gameplay plan only when bound to this evidence."""
    if evidence is None or solver_artifact_id is None or state is None:
        return None
    execution = getattr(state, 'execution', None)
    if execution is None or execution.status != Lifecycle.COMPLETED:
        return None
    plans = tuple(item for item in repository.store.execution_output_artifacts(execution.id)
                  if item.artifact_type == 'gameplay_plan')
    if len(plans) != 1 or not repository.has_payload(plans[0].id):
        return None
    try:
        presentation = repository.payload(plans[0].id)
        decision = repository.gameplay_decision(plans[0].id)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if not isinstance(presentation, dict) or decision is None:
        return None
    plan, bound_evidence = decision
    inputs = presentation.get('decision_inputs')
    if (not isinstance(plan, GameplayPlan) or bound_evidence is not evidence
            or not isinstance(inputs, dict)
            or inputs.get('solver_result') != solver_artifact_id
            or (observation_id is not None and inputs.get('observation') != observation_id)):
        return None
    return plan
