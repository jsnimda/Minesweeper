"""Associate live Recognition selections with retained Performance measurements."""
from ..recognition.game_association import associate_games
from ..recognition.state import SOLVER_KINDS


_GEOMETRY_MEASUREMENTS = {
    'geometry': ((), 'Geometry recognition for one grid.'),
    'preliminary': (('preliminary',), 'Preliminary search across the grid’s trials.'),
    'plan': (('preparation',), 'Preparation of the grid’s initial observation plan.'),
    'observations': (('final',), 'Shared final inference and boundary search for this grid.'),
    'observation': (('final',), 'Shared final inference and boundary search for this grid, including batched work and evidence reuse.'),
    'lattice': (('decoding', 'lattice'), 'Lattice estimation for one grid.'),
    'validation': (('decoding', 'validation'), 'Candidate rectangle validation for one grid.'),
}


def _producer_owner(selection, kind, index, image, pipeline):
    if kind == 'detection':
        return selection.detection_identity
    if kind == 'numeric':
        return selection.current_numeric_result(index, image, pipeline)
    if kind == 'cell':
        return selection.cell_result_for(selection.snapshot.geometry_id(index))
    if kind in _GEOMETRY_MEASUREMENTS or kind == 'trial':
        return selection.geometry_identity


def viewer_producer(selection, image, pipeline, live):
    """Resolve only the producer of the actual viewer hit, without related results."""
    identity = selection.selected
    if selection.snapshot is None or selection.snapshot.node(identity) is None:
        return None
    return live.operation_for(_producer_owner(selection, identity.kind, identity.index, image, pipeline))


def recognition_performance(selection, identity, image, pipeline, live, panel):
    snapshot = selection.snapshot
    if snapshot is None or identity is None or identity.kind in SOLVER_KINDS:
        return ()
    inspections = {}

    def add(owner, path, scope, key):
        reference = live.operation_for(owner)
        if reference is not None and key not in inspections:
            if (value := panel.inspection_for(reference, path, scope, key)) is not None:
                inspections[key] = value

    def numeric(index):
        value = _producer_owner(selection, 'numeric', index, image, pipeline)
        if value is not None:
            add(value, (f'numeric:{id(value)}',), 'Recognition of one numeric display.', ('numeric', index))

    def cell(geometry_id, *, individual=False):
        if geometry_id is None:
            return
        value = _producer_owner(selection, 'cell', geometry_id.index, image, pipeline)
        if value is not None:
            scope = ('Shared grid-level cell recognition, including batched work and any reused predictions.'
                     if individual else 'Cell recognition for one grid, including any batched work.')
            add(value, (f'cell:{id(value)}',), scope, ('cell', geometry_id.index))

    def geometry(identity):
        if identity.kind == 'trial':
            trial = snapshot.resolve(identity)
            path = ('preliminary', str(trial.index))
            scope = 'Recorded predictor and lattice fitting intervals for one preliminary trial.'
        else:
            path, scope = _GEOMETRY_MEASUREMENTS[identity.kind]
        add(_producer_owner(selection, identity.kind, identity.index, image, pipeline),
            ('geometry', str(identity.index), *path), scope,
            (identity.kind, identity.index, identity.subindex))

    if identity.kind in ('game', 'unassociated'):
        first_detection = snapshot.detection_id(0)
        if first_detection is None or identity.snapshot is not first_detection.snapshot or identity.subindex is not None:
            return ()
        games = associate_games(snapshot.result.detections)
        indices = (next((game.detection_indices for game in games.games if game.anchor_index == identity.index), ())
                   if identity.kind == 'game' else games.unassociated_indices)
    elif snapshot.node(identity) is None:
        return ()
    else:
        if identity == selection.selected and selection.selected_cell is not None:
            cell(selection.geometry_id(), individual=True)
        if identity.kind == 'detection':
            indices = (identity.index,)
        elif identity.kind == 'numeric':
            numeric(identity.index)
            return tuple(inspections.values())
        elif identity.kind == 'cell':
            cell(snapshot.geometry_id(identity.index))
            return tuple(inspections.values())
        else:
            geometry(identity)
            return tuple(inspections.values())

    if indices:
        add(_producer_owner(selection, 'detection', None, image, pipeline),
            ('detection',), 'Shared screenshot-level detection across all results.',
            ('detection',))
    for index in indices:
        numeric(index)
        for node in snapshot.node(snapshot.detection_id(index)).children:
            geometry(node.id)
            cell(node.id)
    return tuple(inspections.values())
