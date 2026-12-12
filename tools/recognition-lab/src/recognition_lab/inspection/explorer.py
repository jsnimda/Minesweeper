"""Presentation data and viewer selection policy for recognition results."""
from dataclasses import dataclass

from grid_geometry.recognition.inference_policy import INFERENCE_POLICIES, SPARSE_TILES

from ..recognition.state import ResultId


@dataclass(frozen=True)
class ExplorerItem:
    identity: ResultId
    label: str
    summary: str
    children: tuple['ExplorerItem', ...] = ()


def _validation_status(validation):
    if validation is None:
        return 'Unavailable'
    accepted = getattr(validation, 'accepted', None)
    if accepted is True:
        return 'Accepted'
    if accepted is False:
        return 'Rejected'
    return 'Unavailable'


def explorer_items(snapshot):
    """Describe the snapshot's actual nodes, retaining each complete ID."""
    if snapshot is None:
        return ()
    counts = {}

    def describe(node):
        identity = node.id
        data = snapshot.resolve(identity)
        if identity.kind == 'detection':
            counts[data.name] = counts.get(data.name, 0) + 1
            label = f'{data.name.replace("_", " ").title()} {counts[data.name]}'
            summary = f'Confidence {data.confidence:.3f}'
        elif identity.kind == 'geometry':
            label = 'Geometry result'
            if snapshot.result.carried_geometry:
                label += ' (carried forward)'
            if snapshot.detection_index(identity) is None:
                label += ' (unassociated)'
            compact = data.compact_result
            summary = 'Incomplete · validation unavailable' if compact is None else _validation_status(compact)
            if compact is not None and compact.candidate_geometry is None:
                summary += ' · extent unavailable'
        elif identity.kind == 'preliminary':
            label = 'Preliminary search'
            summary = f'{len(data.trials)} trials · {data.termination}'
        elif identity.kind == 'trial':
            label = f'Trial {identity.subindex}'
            search = snapshot.grid(identity).compact_result.search
            status = ('Selected' if search.selected_trial is data else
                      'Fitted' if data.local_accepted else 'Unresolved')
            summary = f'Scale {data.scale:g} · {status}'
        elif identity.kind == 'plan':
            label = 'Initial observation plan'
            prepared = data.prepared
            if prepared.layout is None:
                nx, ny = prepared.reference_layout
                summary = f'{len(prepared.tiles)} initial · full layout {nx} × {ny}'
            else:
                nx, ny = prepared.layout
                summary = f'{nx} × {ny} tiles'
            if prepared.inference_policy == SPARSE_TILES:
                summary = f'{INFERENCE_POLICIES[SPARSE_TILES]} · {summary}'
        elif identity.kind == 'observations':
            label = 'Observations'
            initial = len(set(data.initial_indices))
            summary = f'{len(data.observations)} unique · {initial} initial · {len(data.observations) - initial} retry'
        elif identity.kind == 'observation':
            label = f'Observation {identity.subindex}'
            search = snapshot.grid(identity).compact_result.boundary_search
            role = 'Initial' if identity.subindex in search.initial_indices else 'Retry'
            summary = f'{role} · {"Evidence available" if data.predicted else "No prediction"}'
        elif identity.kind == 'lattice':
            label = 'Fitted lattice'
            # Consensus has pitch and origin, but no board dimensions. A global
            # extent, when available, is a separate object and is labeled as such.
            grid = snapshot.grid(identity)
            extent = grid.compact_result.candidate_geometry
            summary = (f'Board extent {extent.rows} × {extent.columns}'
                       if extent is not None else 'Board extent unavailable')
        else:
            label = 'Validation'
            summary = _validation_status(data)
        return ExplorerItem(identity, label, summary, tuple(describe(child) for child in node.children))

    return tuple(describe(node) for node in snapshot.roots)
