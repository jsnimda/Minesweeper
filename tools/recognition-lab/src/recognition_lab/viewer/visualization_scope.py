"""Selection-derived visibility and observation-local overlay scope."""
from dataclasses import dataclass

from PySide6.QtCore import QSignalBlocker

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


@dataclass(frozen=True)
class VisualizationDefaults:
    visible: frozenset[str]
    scope: VisualizationScope


def resolve_visualization(snapshot, identity, *, association=None):
    """Resolve only existing identities and associations; no proximity inference."""
    detection_layers = {'detections', 'detection_labels'}
    overview = VisualizationDefaults(frozenset(detection_layers | {'numeric', 'inspection', 'boundaries'}), VisualizationScope())
    def with_inspection(defaults):
        return VisualizationDefaults(defaults.visible | frozenset(('inspection',)), defaults.scope)
    if snapshot is None or identity is None:
        return overview
    detections = snapshot.result.detections
    token = (snapshot.detection_id(0).snapshot if detections else
             snapshot.geometry_id(0).snapshot if snapshot.result.grids else None)
    if identity.snapshot is not token:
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
        return with_inspection(VisualizationDefaults(overview.visible, VisualizationScope(indices, grids)))
    if identity.kind == 'unassociated':
        if not association.unassociated_indices:
            return overview
        indices = frozenset(association.unassociated_indices)
        grids = frozenset(i for i, g in enumerate(snapshot.result.grids)
                          if g.detection_index in indices and detections[g.detection_index].name == 'grid')
        return with_inspection(VisualizationDefaults(frozenset(detection_layers), VisualizationScope(indices, grids)))
    if snapshot.node(identity) is None:
        return overview
    index = snapshot.detection_index(identity)
    indices = frozenset((index,)) if index is not None else frozenset()
    if identity.kind in ('detection', 'numeric'):
        grids = frozenset(i for i, g in enumerate(snapshot.result.grids)
                          if g.detection_index == index and index is not None and detections[index].name == 'grid')
        visible = detection_layers.copy()
        if identity.kind == 'detection' and index is not None and detections[index].name == 'grid':
            visible.add('boundaries')
        if identity.kind == 'numeric' or (index is not None and detections[index].name in ('timer', 'mine_counter')):
            visible.add('numeric')
        return with_inspection(VisualizationDefaults(frozenset(visible), VisualizationScope(indices, grids)))
    geometry = snapshot.owning_geometry(identity)
    grids = frozenset((geometry.index,)) if geometry is not None else frozenset()
    kind = identity.kind
    boxes = ()
    plan = None
    observation = None
    allow_observations = True
    if kind in ('geometry', 'lattice', 'validation'):
        visible = {'boundaries'}
    elif kind == 'cell':
        visible = {'cell', 'boundaries'}
    elif kind == 'preliminary':
        allow_observations = False
        visible = detection_layers | {'crops'}
        boxes = (tuple(snapshot.resolve(identity).domain),)
    elif kind == 'trial':
        allow_observations = False
        visible = {'crops'}
        tile = snapshot.prepared(identity)
        if tile is not None:
            from ..inspection.observation_view import canvas_bounds
            boxes = (canvas_bounds(tile),)
    elif kind == 'plan':
        allow_observations = False
        visible = detection_layers | {'tiles', 'initial_tiles'}
        from ..inspection.observation_view import canvas_bounds
        plan = tuple(canvas_bounds(tile) for tile in snapshot.resolve(identity).prepared.tiles)
    elif kind == 'observations':
        visible = {'tiles', 'initial_tiles', 'retry_tiles'}
    elif kind == 'observation':
        visible = {'tiles', 'initial_tiles', 'retry_tiles'}
        observation = identity.subindex
        tile = snapshot.prepared(identity)
        if tile is not None:
            from ..inspection.observation_view import canvas_bounds
            boxes = (canvas_bounds(tile),)
    else:
        visible = set()
    return with_inspection(VisualizationDefaults(frozenset(visible), VisualizationScope(indices, grids, observation, boxes, plan, allow_observations)))


class VisualizationState:
    """Apply selection defaults and track rendering prerequisites."""
    def __init__(self, widgets, automatic, groups):
        self.widgets = widgets
        self.automatic = automatic
        self.groups = groups
        self.context = None
        self.scope = VisualizationScope()
        self._resolved = None
        self._association_token = None
        self._association = None
        self.availability = {key: True for key in widgets}

    def set_availability(self, availability):
        """Update rendering prerequisites independently of requested visibility."""
        self.availability = {key: bool(availability.get(key, False)) for key in self.widgets}

    def reset_selection_context(self):
        self._resolved = None
        self.context = None

    def effective(self, key):
        return self.availability.get(key, False) and self.widgets[key].isChecked()

    def sync(self, snapshot, identity, detection_token=None, image_token=None, *, force=False):
        if identity is None:
            context = ('overview', image_token)
        elif (snapshot is not None and detection_token is not None
              and identity.kind in ('game', 'unassociated', 'detection')):
            context = (detection_token, identity.kind, identity.index)
        else:
            value = snapshot.resolve(identity) if snapshot is not None else None
            context = (snapshot, identity, id(value) if identity.kind in ('numeric', 'cell') else None)
        resolution_key = (snapshot, identity)
        if not force and context == self.context and resolution_key == self._resolved:
            return
        association = None
        if snapshot is not None and identity is not None and identity.kind in ('game', 'unassociated'):
            association_token = detection_token if detection_token is not None else snapshot
            if self._association_token is not association_token or self._association is None:
                self._association = associate_games(snapshot.result.detections)
                self._association_token = association_token
            association = self._association
        defaults = resolve_visualization(snapshot, identity, association=association)
        if self.scope != defaults.scope:
            self.scope = defaults.scope
        self._resolved = resolution_key
        if force or context != self.context:
            self.context = context
            for key, widget in self.widgets.items():
                if self.automatic[self.groups[key]].isChecked():
                    with QSignalBlocker(widget):
                        widget.setChecked(key in defaults.visible)
