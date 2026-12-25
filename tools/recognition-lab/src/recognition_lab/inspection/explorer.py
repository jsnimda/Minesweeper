"""Presentation data and viewer selection policy for recognition results."""
from dataclasses import dataclass, replace
from collections import Counter

from grid_geometry.recognition.inference_policy import INFERENCE_POLICIES, SPARSE_TILES

from ..recognition.state import ResultId, solver_id
from ..recognition.results import NumericFailure
from ..recognition.game_association import associate_games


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


def solver_item(owner, evidence):
    analysis = evidence.analysis
    partition = analysis.partition
    label = 'Constraint components'
    if partition is not None:
        label += f' ({len(partition)})'
    children = tuple(
        ExplorerItem(solver_id(owner, evidence, 'component', index),
                     f'Component {index + 1}', f'{len(component.variables)} variables')
        for index, component in enumerate(partition or ()))
    collection = ExplorerItem(solver_id(owner, evidence, 'components'), label,
                              'Unavailable' if partition is None else '', children)
    return ExplorerItem(solver_id(owner, evidence), 'Solver analysis',
                        analysis.method.value.replace('_', ' '), (collection,))


def explorer_items(snapshot, selection=None, *, describe_recorded=None):
    """Describe the snapshot's actual nodes, retaining each complete ID."""
    if snapshot is None:
        return ()
    counts = {}

    def describe(node):
        identity = node.id
        data = snapshot.resolve(identity)
        if describe_recorded is not None and identity.kind != 'detection':
            label, summary = describe_recorded(identity, data)
        elif identity.kind == 'detection':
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
            elif compact is not None:
                extent = compact.candidate_geometry
                summary = f'{extent.rows} × {extent.columns} · {summary}'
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
        children = tuple(describe(child) for child in node.children)
        if describe_recorded is not None and identity.kind == 'detection':
            children += snapshot.solver_items(identity.index)
        return ExplorerItem(identity, label, summary, children)

    association = associate_games(snapshot.result.detections)
    detection_nodes = {node.id.index: node for node in snapshot.roots if node.id.kind == 'detection'}
    order = {name: i for i, name in enumerate(
        ('game_region', 'game_content', 'grid', 'mine_counter', 'timer', 'reset_button'))}

    def group(indices, identity, label):
        indices = sorted(indices, key=lambda i: (order.get(snapshot.result.detections[i].name, len(order)), i))
        totals = Counter(snapshot.result.detections[i].name for i in indices)
        seen = Counter()
        children = []
        for i in indices:
            name = snapshot.result.detections[i].name
            seen[name] += 1
            text = name.replace('_', ' ').title()
            if totals[name] > 1:
                text += f' {seen[name]}'
            item = replace(describe(detection_nodes[i]), label=text)
            if selection is not None:
                extra = []
                numeric_id = ResultId(item.identity.snapshot, 'numeric', i)
                if snapshot.node(numeric_id) is not None:
                    numeric = snapshot.resolve(numeric_id)
                    summary = ('Failed' if isinstance(numeric, NumericFailure) else
                               numeric.inference.text or 'Empty prediction')
                    extra.append(ExplorerItem(numeric_id, 'Numeric result', summary))
                for geometry in item.children:
                    cell_id = ResultId(item.identity.snapshot, 'cell', geometry.identity.index)
                    if geometry.identity.kind == 'geometry' and snapshot.node(cell_id) is not None:
                        cell = snapshot.resolve(cell_id)
                        count = int(cell.board.extraction_valid.sum())
                        extra.append(ExplorerItem(cell_id, 'Cell recognition', f'{count} cells recognized'))
                        evidence = selection.solver_evidence(geometry.identity)
                        if evidence is not None:
                            extra.append(solver_item(geometry.identity, evidence))
                item = replace(item, children=item.children + tuple(extra))
            children.append(item)
        return ExplorerItem(identity, label, f'{len(indices)} detections', tuple(children))

    token = next(iter(detection_nodes.values())).id.snapshot if detection_nodes else None
    groups = [group(game.detection_indices, ResultId(token, 'game', game.anchor_index), f'Game {i + 1}')
              for i, game in enumerate(association.games)]
    if association.unassociated_indices:
        groups.append(group(association.unassociated_indices, ResultId(token, 'unassociated', 0),
                            'Unassociated detections'))
    groups.extend(describe(node) for node in snapshot.roots if node.id.kind != 'detection')
    return tuple(groups)
