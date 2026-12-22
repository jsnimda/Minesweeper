"""Selection-derived recognition and observation overlay scope."""
from dataclasses import dataclass

from ..recognition.game_association import associate_games


@dataclass(frozen=True)
class VisualizationScope:
    # None means all; an empty set means none.
    detections: frozenset[int] | None = None
    grids: frozenset[int] | None = None
    observation: int | None = None
    diagnostic_boxes: tuple[tuple[float, float, float, float], ...] = ()
    plan_boxes: tuple[tuple[float, float, float, float], ...] | None = None
    allow_observations: bool = True
    recognition_labels: bool = True
    automatic_diagnostic: str | None = None


def resolve_visualization(snapshot, identity, *, association=None):
    """Resolve only existing identities and associations; no proximity inference."""
    overview = VisualizationScope()
    if snapshot is None or identity is None:
        return overview
    detections = snapshot.result.detections
    token = (snapshot.detection_id(0).snapshot if detections else
             snapshot.geometry_id(0).snapshot if snapshot.result.grids else None)
    if identity.kind in ('game', 'unassociated') and identity.snapshot != token:
        return overview
    if identity.kind in ('game', 'unassociated') and association is None:
        association = associate_games(detections)
    if identity.kind == 'game':
        game = next((g for g in association.games if g.anchor_index == identity.index), None)
        if game is None:
            return overview
        indices = frozenset(game.detection_indices)
        grids = frozenset(i for i, g in enumerate(snapshot.result.grids)
                          if g.detection_index in indices and detections[g.detection_index].name == 'grid')
        return VisualizationScope(indices, grids)
    if identity.kind == 'unassociated':
        if not association.unassociated_indices:
            return overview
        indices = frozenset(association.unassociated_indices)
        grids = frozenset(i for i, g in enumerate(snapshot.result.grids)
                          if g.detection_index in indices and detections[g.detection_index].name == 'grid')
        return VisualizationScope(indices, grids)
    if snapshot.node(identity) is None:
        return overview
    index = snapshot.detection_index(identity)
    indices = frozenset((index,)) if index is not None else frozenset()
    if identity.kind in ('detection', 'numeric'):
        grids = frozenset(i for i, g in enumerate(snapshot.result.grids)
                          if g.detection_index == index and index is not None and detections[index].name == 'grid')
        return VisualizationScope(indices, grids)
    geometry = snapshot.owning_geometry(identity)
    grids = frozenset((geometry.index,)) if geometry is not None else frozenset()
    kind = identity.kind
    boxes = ()
    plan = None
    observation = None
    allow_observations = True
    if kind == 'preliminary':
        allow_observations = False
        boxes = (tuple(snapshot.resolve(identity).domain),)
    elif kind == 'trial':
        allow_observations = False
        tile = snapshot.prepared(identity)
        if tile is not None:
            from ..inspection.observation_view import canvas_bounds
            boxes = (canvas_bounds(tile),)
    elif kind == 'plan':
        allow_observations = False
        from ..inspection.observation_view import canvas_bounds
        plan = tuple(canvas_bounds(tile) for tile in snapshot.resolve(identity).prepared.tiles)
    elif kind == 'observation':
        observation = identity.subindex
        tile = snapshot.prepared(identity)
        if tile is not None:
            from ..inspection.observation_view import canvas_bounds
            boxes = (canvas_bounds(tile),)
    automatic_diagnostic = {
        'geometry': 'crops', 'preliminary': 'crops', 'trial': 'crops',
        'plan': 'plan', 'observations': 'tiles', 'observation': 'tiles',
    }.get(kind)
    if kind == 'trial' and not boxes:
        automatic_diagnostic = None
    return VisualizationScope(indices, grids, observation, boxes, plan, allow_observations,
                              recognition_labels=kind != 'cell', automatic_diagnostic=automatic_diagnostic)


class VisualizationState:
    """Track selection scope and rendering prerequisites."""
    def __init__(self, widgets):
        self.widgets = widgets
        self.context = None
        self.scope = VisualizationScope()
        self._resolved = None
        self._association_token = None
        self._association = None
        self.availability = {key: True for key in widgets}

    def set_availability(self, availability):
        """Update rendering prerequisites independently of requested visibility."""
        self.availability = {key: bool(availability.get(key, False)) for key in self.widgets}

    def effective(self, key):
        return self.availability.get(key, False) and self.widgets[key].isChecked()

    def sync(self, snapshot, identity, detection_token=None, image_token=None):
        self.context = ('overview', image_token) if identity is None else None
        derived_available = (snapshot.resolve(identity) is not None
                             if snapshot is not None and identity is not None
                             and identity.kind in ('cell', 'numeric') else None)
        resolution_key = (snapshot, identity, derived_available)
        if resolution_key == self._resolved:
            return
        association = None
        if snapshot is not None and identity is not None and identity.kind in ('game', 'unassociated'):
            association_token = detection_token if detection_token is not None else snapshot
            if self._association_token is not association_token or self._association is None:
                self._association = associate_games(snapshot.result.detections)
                self._association_token = association_token
            association = self._association
        scope = resolve_visualization(snapshot, identity, association=association)
        if self.scope != scope:
            self.scope = scope
        self._resolved = resolution_key
