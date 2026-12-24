"""Select display evidence within a gameplay record's causal scope."""
from dataclasses import dataclass, replace
from math import isfinite

from ..execution import ArtifactReference, Execution, Iteration, Lifecycle, Operation
from .resolution import IMAGE_TYPES, resolve_state
from ..recognition.results import DetectionResult, GeometryEvidence
from ..recognition.results import CellEvidence

WORKFLOWS = ('gameplay', 'recapture and analyze')


def is_gameplay(state):
    return state.execution is not None and state.execution.name in WORKFLOWS


def only(items, kinds):
    matches = [item for item in items if item.artifact_type in kinds]
    return matches[0] if len(matches) == 1 else None


def payload(repo, ref):
    try:
        return repo.payload(ref.id) if ref is not None else None
    except (KeyError, ValueError):
        return None


@dataclass(frozen=True)
class GameplayView:
    observation: ArtifactReference | None
    cell: ArtifactReference | None = None
    solver: ArtifactReference | None = None
    status: str = ''


def capture_accepted(repo, image):
    if image is None or image.artifact_type != 'gameplay_recapture':
        return False
    stage = repo.store.artifact_producer(image.id)
    if not isinstance(stage, Operation):
        return False
    metadata = payload(repo, only(repo.store.output_artifacts(stage.id), ('gameplay_capture_metadata',)))
    return (stage.name == 'Recapture' and stage.status == Lifecycle.COMPLETED
            and isinstance(metadata, dict) and metadata.get('observation') == image.id)


def stage_view(repo, state, stage):
    store = repo.store
    execution = state.execution
    inputs = store.input_artifacts(stage.id)
    outputs = store.output_artifacts(stage.id)
    if stage.name == 'Recapture':
        image = only(outputs, IMAGE_TYPES)
        accepted = capture_accepted(repo, image)
        return GameplayView(image, status='Accepted recapture' if accepted else 'Rejected or unconfirmed capture')
    if stage.name == 'Cell recognition':
        image = only(inputs, IMAGE_TYPES)
        cell = only(outputs, ('recognition_cells',))
        capture = store.artifact_producer(image.id) if image is not None else None
        accepted = (capture_accepted(repo, image) and capture.iteration_id == stage.iteration_id)
        return GameplayView(image, cell if accepted and stage.status == Lifecycle.COMPLETED else None,
                            status='Recognition input · accepted recapture' if accepted
                            else 'Recognition input · capture acceptance unavailable')
    if stage.name == 'Solver analysis':
        cell = only(inputs, ('recognition_cells',))
        producer = store.artifact_producer(cell.id) if cell is not None else None
        source = stage_view(repo, state, producer) if (
            isinstance(producer, Operation) and producer.name == 'Cell recognition'
            and producer.iteration_id == stage.iteration_id) else GameplayView(None)
        solver = only(outputs, ('solver_result',)) if stage.status == Lifecycle.COMPLETED else None
        return replace(source, cell=cell if source.cell == cell else None, solver=solver,
                       status='Solver analysis input')
    if stage.name == 'Mouse execution':
        return pre_action(repo, execution, only(inputs, ('gameplay_plan',)))
    return GameplayView(None)


def pre_action(repo, execution, plan_ref):
    store = repo.store
    inputs = store.input_artifacts(execution.id)
    image = only(inputs, IMAGE_TYPES)
    view = GameplayView(image, status='Pre-action evidence · the physical game may have changed')
    plan = payload(repo, plan_ref)
    if plan_ref is None or plan_ref.producer_id != execution.id or not isinstance(plan, dict) or image is None:
        return view
    roles = plan.get('decision_inputs')
    grid = plan.get('grid')
    if not isinstance(roles, dict) or not isinstance(grid, dict) or roles.get('observation') != image.id:
        return view

    def bound(role, kind):
        return next((ref for ref in inputs if ref.id == roles.get(role) and ref.artifact_type == kind), None)

    cell = bound('recognition', 'recognition_cells')
    detection = bound('detection', 'recognition_detection')
    geometry = bound('geometry', 'recognition_geometry')
    solver = bound('solver_result', 'solver_result')
    logical = bound('solver_input', 'solver_input')
    resolved = resolve_state(repo, cell.producer_id) if cell is not None and cell.producer_id is not None else None
    decision = repo.gameplay_decision(plan_ref.id)
    if (solver is not None and logical is not None and cell is not None
            and repo.has_payload(logical.id)
            and repo.solver_sources(solver.id) == (logical.id, cell.id)
            and decision is not None and decision[1] is payload(repo, solver)):
        producer = store.artifact_producer(solver.id)
        if producer is None:
            view = replace(view, solver=solver)
        elif producer.status == Lifecycle.COMPLETED and (
                isinstance(producer, Execution) and producer.name == 'solver analysis'
                or isinstance(producer, Operation) and producer.name == 'Solver analysis'
                and store.get(producer.execution_id).name in WORKFLOWS):
            consumed = store.input_artifacts(producer.id)
            if (only(consumed, ('solver_input',)) == logical
                    and only(consumed, ('recognition_cells',)) == cell
                    and (isinstance(producer, Operation) or (
                        only(consumed, IMAGE_TYPES) == image
                        and only(consumed, ('recognition_detection',)) == detection
                        and only(consumed, ('recognition_geometry',)) == geometry))):
                view = replace(view, solver=solver)
    snapshot = payload(repo, cell)
    if (not isinstance(snapshot, CellEvidence) or snapshot.detection_index != grid.get('detection_index')
            or detection is None or geometry is None
            or repo.cell_sources(cell.id) != (image.id, detection.id, geometry.id)
            or (resolved is not None and resolved.record.status != Lifecycle.COMPLETED)):
        return replace(view, solver=None)
    if resolved is not None and is_gameplay(resolved):
        binding = recognition_binding(repo, resolved.record, cell)
        if binding is None or binding['grid'] != grid:
            return replace(view, solver=None)
    else:
        fitted = payload(repo, geometry)
        index = grid.get('index')
        geometry_binding = repo.geometry_binding(geometry.id)
        indices = geometry_binding.grid_indices if geometry_binding is not None else None
        expected_index = snapshot.geometry_index if indices is None else (
            indices.index(snapshot.geometry_index) if snapshot.geometry_index in indices else None)
        if (fitted is not snapshot.geometry or type(index) is not int
                or grid.get('kind') != 'geometry' or expected_index != index):
            return replace(view, solver=None)
    return replace(view, cell=cell)


def gameplay_views(repo, state):
    """The first view is the default. Alternate images are independent scopes."""
    store = repo.store
    record = state.record
    if isinstance(record, Operation):
        return (stage_view(repo, state, record),)
    iterations = (record,) if isinstance(record, Iteration) else store.children(record.id)
    views = {}
    plan = only(store.output_artifacts(state.execution.id), ('gameplay_plan',))
    initial = pre_action(repo, state.execution, plan)
    if state.execution.name != 'gameplay':
        initial = replace(initial, status='Original observation')
    latest = initial
    if initial.observation is not None:
        views[initial.observation.id] = initial
    for iteration in iterations:
        if not isinstance(iteration, Iteration):
            continue
        stages = store.children(iteration.id)
        for name in ('Recapture', 'Cell recognition', 'Solver analysis'):
            matches = [op for op in stages if op.name == name]
            if len(matches) != 1:
                continue
            view = stage_view(repo, state, matches[0])
            image = view.observation
            if image is None:
                continue
            if name == 'Recapture':
                views[image.id] = view
                if capture_accepted(repo, image):
                    latest = view
            elif (latest.observation == image and capture_accepted(repo, image)
                  and view.cell is not None and (name == 'Cell recognition' or view.solver is not None)):
                latest = views[image.id] = view
    return (latest, *(view for view in views.values() if view.observation != latest.observation))


def recognition_binding(repo, stage, cell):
    binding = payload(repo, only(repo.store.output_artifacts(stage.id), ('gameplay_recognition_binding',)))
    if (stage.status == Lifecycle.COMPLETED and isinstance(binding, dict)
            and binding.get('recognition') == cell.id and binding.get('geometry_carried') is True
            and isinstance(binding.get('grid'), dict) and isinstance(binding.get('reused_grid'), dict)):
        return binding


def reused_grid(repo, cell, image, *, seen=frozenset()):
    """Return the original fitted grid index and its exact dependencies."""
    store = repo.store
    stage = store.artifact_producer(cell.id)
    if not isinstance(stage, Operation) or cell.id in seen:
        return None
    binding = recognition_binding(repo, stage, cell)
    inputs = store.input_artifacts(stage.id)
    detection = only(inputs, ('recognition_detection',))
    geometry = only(inputs, ('recognition_geometry',))
    if (binding is None or only(inputs, IMAGE_TYPES) != image or detection is None or geometry is None
            or (retained := repo.geometry_binding(geometry.id)) is None
            or retained.detection_id != detection.id
            or not capture_accepted(repo, image)):
        return None
    execution = store.get(stage.execution_id)
    base = only(store.input_artifacts(execution.id), IMAGE_TYPES)
    if base is None or base == image:
        return None
    plan = payload(repo, only(store.output_artifacts(execution.id), ('gameplay_plan',)))
    reused = binding['reused_grid']
    if isinstance(plan, dict) and plan.get('grid') != reused:
        return None
    snapshot = payload(repo, cell)
    fitted = payload(repo, geometry)
    detected = payload(repo, detection)
    capture = store.artifact_producer(image.id)
    if capture.iteration_id != stage.iteration_id:
        return None
    metadata = payload(repo, only(store.output_artifacts(capture.id), ('gameplay_capture_metadata',)))
    dimensions = repo.image_dimensions(image.id)
    if (not isinstance(snapshot, CellEvidence)
            or repo.cell_sources(cell.id) != (image.id, detection.id, geometry.id)
            or snapshot.geometry is not fitted
            or snapshot.detection_index != binding['grid'].get('detection_index')
            or not isinstance(fitted, GeometryEvidence) or not isinstance(detected, DetectionResult)
            or dimensions is None or dimensions != repo.image_dimensions(base.id)
            or metadata.get('dimensions') != dimensions):
        return None
    mapping = metadata.get('desktop_mapping')
    if (not isinstance(mapping, dict)
            or not all(isinstance(mapping.get(key), (int, float)) and isfinite(mapping[key])
                       for key in ('origin_x', 'origin_y', 'logical_width', 'logical_height'))
            or min(mapping['logical_width'], mapping['logical_height']) <= 0
            or (mapping.get('pixel_width'), mapping.get('pixel_height')) != metadata['dimensions']
            or (isinstance(plan, dict) and plan.get('desktop_mapping') != mapping)):
        return None
    index = reused.get('detection_index')
    original_index = reused.get('index')
    current_grid = binding['grid']
    if (current_grid.get('kind') != 'geometry' or current_grid.get('index') != 0
            or snapshot.detection_index != 0 or reused.get('kind') != 'geometry'):
        return None
    if fitted.detection is not detected:
        return None
    fitted_on_base = retained.source_id == base.id
    if retained.display_id == base.id and retained.grid_indices is not None:
        index, = retained.detection_indices
        original_index, = retained.grid_indices
        fitted_on_base = True
    if base.artifact_type == 'gameplay_recapture':
        previous_capture = store.artifact_producer(base.id)
        if not capture_accepted(repo, base):
            return None
        previous_metadata = payload(repo, only(store.output_artifacts(previous_capture.id),
                                               ('gameplay_capture_metadata',)))
        if previous_metadata.get('desktop_mapping') != mapping:
            return None
        if not fitted_on_base:
            previous = [op for op in store.children(previous_capture.iteration_id) if op.name == 'Cell recognition']
            previous_cell = (only(store.output_artifacts(previous[0].id), ('recognition_cells',))
                             if len(previous) == 1 else None)
            if previous_cell is None:
                return None
            previous_binding = recognition_binding(repo, previous[0], previous_cell)
            if previous_binding is None or previous_binding['grid'] != reused:
                return None
            original = reused_grid(repo, previous_cell, base, seen=seen | {cell.id})
            if original is None or original[:2] != (detection, geometry):
                return None
            index, original_index = original[2:]
    else:
        initial = store.initial_artifacts(base.input_context_id)
        if base in initial:
            original_metadata = payload(repo, only(initial, ('acquisition_metadata',)))
            if not isinstance(original_metadata, dict) or original_metadata.get('desktop_mapping') != mapping:
                return None
        if not fitted_on_base:
            return None
    if (type(index) is not int or type(original_index) is not int
            or not 0 <= index < len(detected.detections) or not 0 <= original_index < len(fitted.grids)
            or detected.detections[index].name != 'grid'):
        return None
    grid = fitted.grids[original_index]
    width, height = dimensions
    edges = grid.accepted_geometry
    original_detection = (grid.detection_index if fitted.detection_indices is None
                          else fitted.detection_indices[grid.detection_index])
    if (edges is None or original_detection != index
            or snapshot.geometry_index != original_index or snapshot.original_detection_index != index
            or tuple(tuple(axis) for axis in edges) != tuple(tuple(axis) for axis in (snapshot.board.x_edges, snapshot.board.y_edges))
            or not (0 <= edges[0][0] < edges[0][-1] <= width
                    and 0 <= edges[1][0] < edges[1][-1] <= height)):
        return None
    return detection, geometry, index, original_index
