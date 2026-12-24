"""Resolve recorded state without reading artifact payloads."""
from dataclasses import dataclass

from ..execution import ArtifactReference, Execution, InputContext, Iteration, Operation

IMAGE_TYPES = frozenset({'image', 'gameplay_recapture'})


@dataclass(frozen=True)
class ResolvedArtifact:
    reference: ArtifactReference
    roles: tuple[str, ...]
    available: bool
    supporting_ids: tuple[str, ...]
    observation_ids: tuple[str, ...]

    @property
    def observation_status(self):
        if not self.observation_ids:
            return 'unavailable'
        if len(self.observation_ids) > 1:
            return 'ambiguous'
        return 'recorded'


@dataclass(frozen=True)
class HistoricalState:
    record: InputContext | Execution | Iteration | Operation
    context: InputContext
    execution: Execution | None
    iteration: Iteration | None
    artifacts: tuple[ResolvedArtifact, ...]

    @property
    def observations(self):
        return tuple(item for item in self.artifacts if item.reference.artifact_type in IMAGE_TYPES)

    def results_for(self, observation_id):
        return tuple(item for item in self.artifacts
                     if item.reference.artifact_type not in IMAGE_TYPES
                     and item.observation_ids == (observation_id,))


def gameplay_cell_binding(repository, references):
    """Return retained remapping evidence for cells produced by gameplay."""
    for ref in references:
        if ref.artifact_type == 'recognition_cells' and ref.producer_id is not None:
            for output in repository.store.output_artifacts(ref.producer_id):
                if output.artifact_type == 'gameplay_recognition_binding' and repository.has_payload(output.id):
                    yield output.id


def displayed_result_link(execution, role=None):
    links = {link.role: link for link in execution.recognition_results}
    if role is not None:
        return links.get(role)
    return links.get('default') or links.get('after') or links.get('before')


def resolve_workflow_result(repository, owner, link):
    """Project a workflow link into the existing recorded presentation state."""
    store = repository.store
    context = store.get(owner.input_context_id)
    source = link.source_id if link is not None else None
    ids = dict.fromkeys((*((source,) if source is not None else ()),
                        *(link.artifact_ids if link is not None else ())))
    carried = any(store.get(identity).artifact_type == 'gameplay_recognition_binding' for identity in ids)
    carried_detections = {binding.detection_id for identity in ids
                          if (binding := repository.geometry_binding(identity)) is not None
                          and binding.detection_indices is not None and binding.display_id == source}
    def observations(identity):
        # The viewer validates gameplay remapping against the explicit binding.
        if cell := (repository.cell_sources(identity) or repository.numeric_sources(identity)):
            return (cell[0],)
        binding = repository.geometry_binding(identity)
        recorded = (None if carried or identity in carried_detections else
                    binding.display_id if binding is not None else repository.detection_source(identity))
        display = recorded or source
        return (display,) if display is not None else ()

    artifacts = tuple(
        ResolvedArtifact(store.get(identity), ('output',), repository.has_payload(identity), (), observations(identity))
        for identity in ids
    )
    return HistoricalState(owner, context, owner, None, artifacts)


def resolve_state(repository, identity: str) -> HistoricalState | None:
    store = repository.store
    try:
        record = store.get(identity)
    except KeyError:
        return None
    if not isinstance(record, (InputContext, Execution, Iteration, Operation)):
        return None

    execution = record if isinstance(record, Execution) else None
    iteration = record if isinstance(record, Iteration) else None
    if isinstance(record, (Iteration, Operation)):
        execution = store.get(record.execution_id)
    if isinstance(record, Operation) and record.iteration_id is not None:
        iteration = store.get(record.iteration_id)
    context = record if isinstance(record, InputContext) else store.get(execution.input_context_id)

    def acquired(work):
        return tuple(store.get(key) for event in store.events(work.id)
                     if event.event_type == 'image_acquired' for key in event.artifact_ids
                     if store.get(key).artifact_type in IMAGE_TYPES)

    def events(work):
        for event in store.events(work.id):
            for key in event.artifact_ids:
                yield store.get(key)
        if isinstance(work, Operation) and work.category == 'acquisition':
            # Acquisition spans describe the accepted acquisition as a whole.
            yield from acquired(store.get(work.execution_id))

    def inputs(work):
        return store.input_artifacts(work.id) if isinstance(work, (Execution, Operation)) else ()

    def outputs(work):
        return store.output_artifacts(work.id) if isinstance(work, (Execution, Operation)) else ()

    def upstream(work, direct_inputs):
        represented = {ref.producer_id for ref in direct_inputs}
        pending = list(reversed(store.predecessors(work.id)))
        seen = {work.id}
        while pending:
            predecessor = pending.pop()
            # The batch precedes recapture in the workflow. Its pre-action
            # observation is unrelated to what the capture backend returned.
            if (isinstance(work, Operation) and work.name == 'Recapture'
                    and isinstance(predecessor, Operation) and predecessor.name == 'Mouse execution'
                    and work.iteration_id == predecessor.iteration_id):
                continue
            if predecessor.id in seen:
                continue
            seen.add(predecessor.id)
            if predecessor.id in represented:
                continue
            yield from outputs(predecessor)
            yield from inputs(predecessor)
            yield from acquired(predecessor)
            pending.extend(reversed(store.predecessors(predecessor.id)))

    def sources(ref):
        if ref.artifact_type in IMAGE_TYPES:
            return ()
        if cell := (repository.cell_sources(ref.id) or repository.numeric_sources(ref.id)):
            return tuple(store.get(identity) for identity in cell if identity is not None)
        if binding := repository.geometry_binding(ref.id):
            return tuple(store.get(identity) for identity in
                         dict.fromkeys((binding.display_id, binding.source_id, binding.detection_id))
                         if identity is not None)
        if solver_binding := repository.solver_sources(ref.id):
            return tuple(store.get(identity) for identity in solver_binding if identity is not None)
        if source_id := repository.detection_source(ref.id):
            return (store.get(source_id),)
        producer = store.artifact_producer(ref.id)
        if producer is None:
            return ()
        if isinstance(producer, Execution) and producer.name in ('gameplay', 'recapture and analyze'):
            # The workflow's input image predates its recapture and subsequent analysis.
            if ref.artifact_type in ('recognition_cells', 'solver_result'):
                return ()
        direct_inputs = inputs(producer)
        return tuple(item for item in (*direct_inputs, *upstream(producer, direct_inputs),
                                       *acquired(producer)) if item.id != ref.id)

    refs = {}
    roles = {}

    def include(items, role):
        for ref in items:
            refs.setdefault(ref.id, ref)
            roles.setdefault(ref.id, {})
            roles[ref.id][role] = None

    if isinstance(record, InputContext):
        include(store.initial_artifacts(record.id), 'initial')
    else:
        owners = [record]
        if isinstance(record, Iteration):
            owners.extend(child for child in store.children(record.id)
                          if isinstance(child, Operation) and child.iteration_id == record.id)
        for owner in owners:
            direct_inputs = inputs(owner)
            include(direct_inputs, 'input')
            include(events(owner), 'event')
            owned_outputs = (store.execution_output_artifacts(owner.id)
                             if isinstance(owner, Execution) else outputs(owner))
            include(owned_outputs, 'output')
            include(upstream(owner, direct_inputs), 'support')

    dependencies = {}
    pending = list(refs.values())
    for ref in pending:
        dependencies[ref.id] = sources(ref)
        for item in dependencies[ref.id]:
            if item.id not in refs:
                pending.append(item)
                include((item,), 'support')

    def observations_for(ref):
        pending = [ref]
        seen = set()
        image_ids = []
        while pending:
            item = pending.pop()
            if item.id in seen:
                continue
            seen.add(item.id)
            if item.artifact_type in IMAGE_TYPES:
                image_ids.append(item.id)
            if binding := repository.geometry_binding(item.id):
                image_ids.append(binding.display_id)
                continue
            if cell := (repository.cell_sources(item.id) or repository.numeric_sources(item.id)):
                image_ids.append(cell[0])
                continue
            if item.artifact_type == 'recognition_cells' and item.producer_id is not None:
                producer = store.get(item.producer_id)
                direct = tuple(source for source in inputs(producer) if source.artifact_type in IMAGE_TYPES)
                if (isinstance(producer, Operation) and producer.category == 'recognition'
                        and len(direct) == 1 and direct[0].artifact_type == 'gameplay_recapture'):
                    # Geometry and detections may originate on another frame.
                    pending.extend(direct)
                    continue
            pending.extend(reversed(dependencies[item.id]))
        return tuple(dict.fromkeys(image_ids))

    return HistoricalState(record, context, execution, iteration, tuple(
        ResolvedArtifact(ref, tuple(roles[ref.id]), repository.has_payload(ref.id),
                         tuple(dict.fromkeys(item.id for item in dependencies[ref.id])),
                         observations_for(ref))
        for ref in refs.values()
    ))
