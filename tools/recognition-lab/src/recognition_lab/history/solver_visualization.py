"""Prepare a read-only solver overlay from explicit execution inputs."""
from dataclasses import dataclass
from fractions import Fraction
from types import SimpleNamespace

from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, Consistency

from ..execution import Lifecycle, Operation
from ..solver_adapter import board_from_recognition
from .resolution import IMAGE_TYPES, resolve_state
from .visualization import CELLS, DETECTION, GEOMETRY, standalone_solver


@dataclass(frozen=True)
class HistoricalSolver:
    detection_index: int
    cell_artifact: object
    analysis: object
    request: object

    @property
    def has_probability_labels(self):
        return (self.analysis.method in (AnalysisMethod.LOCAL_PROBABILITY, AnalysisMethod.GLOBAL_PROBABILITY)
                and any(value is not None for _, value in self.analysis.probabilities or ()))

    @property
    def drawable(self):
        return (self.analysis.status != AnalysisStatus.CONTRADICTORY
                and self.analysis.consistency != Consistency.CONTRADICTORY)


def prepare_solver(repository, state, result, observation, recognition, analysis, *, gameplay=False):
    if observation is None or not observation.available or result is None or analysis is None:
        return None
    store = repository.store
    producer = store.artifact_producer(result.reference.id)
    if producer is None or producer.status != Lifecycle.COMPLETED:
        return None
    if gameplay:
        if not (standalone_solver(producer) or
                isinstance(producer, Operation) and producer.name == 'Solver analysis'):
            return None
        state = resolve_state(repository, producer.id)
    elif (not standalone_solver(state.record) or producer.id != state.record.id
          or result.observation_ids != (observation.reference.id,)):
        return None

    def exact_input(kinds):
        matches = [item for item in state.artifacts
                   if item.reference.artifact_type in kinds and 'input' in item.roles]
        if len(matches) == 1 and matches[0].available:
            return matches[0]
        return None

    image = exact_input(IMAGE_TYPES)
    geometry = exact_input((GEOMETRY,))
    detection = exact_input((DETECTION,))
    cell = exact_input((CELLS,))
    logical = exact_input(('solver_input',))
    observation_id = observation.reference.id
    if cell is None or logical is None or cell.observation_ids != (observation_id,):
        return None
    if standalone_solver(producer):
        if (image is None or image.reference != observation.reference or geometry is None or detection is None
                or geometry.reference.id != recognition.geometry_artifact
                or detection.reference.id != recognition.detection_artifact
                or (not recognition.reused_geometry and
                    any(item.observation_ids != (observation_id,) for item in (geometry, detection)))):
            return None
    elif not recognition.reused_geometry:
        return None

    snapshot = next((value for identity, value in recognition.cell_results if identity == cell.reference.id), None)
    if snapshot is None:
        return None
    index = snapshot.detection_index
    if not 0 <= index < len(recognition.detections) or recognition.detections[index].name != 'grid':
        return None
    board = next((board for i, board in zip(recognition.board_indices, recognition.boards, strict=True)
                  if i == index), None)
    if board is None:
        return None

    try:
        recorded = repository.payload(logical.reference.id)
        if recorded['detection_index'] != index:
            return None
        converted = board_from_recognition(board, recorded['total_mines'])
        if converted.cells != recorded['cells'] or converted.total_mines != recorded['total_mines']:
            return None
        probabilities = analysis['probabilities']
        if probabilities is not None:
            probabilities = tuple((cell, None if value is None else Fraction(value['numerator'], value['denominator']))
                                  for cell, value in probabilities)
            if any(value is not None and not 0 <= value <= 1 for _, value in probabilities):
                return None
        overlay = SimpleNamespace(
            safe=analysis['safe'], mines=analysis['mines'], unresolved=analysis['unresolved'],
            method=AnalysisMethod(analysis['method']), status=AnalysisStatus(analysis['status']),
            consistency=Consistency(analysis['consistency']), probabilities=probabilities,
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    return HistoricalSolver(index, cell.reference.id, overlay, SimpleNamespace(recognition=SimpleNamespace(board=board)))
