"""Selection-derived visibility and observation-local overlay scope."""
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
    """Own manual preferences and temporary overrides for one inspection subject."""
    def __init__(self, settings, widgets):
        from PySide6.QtCore import QSignalBlocker
        self._blocker = QSignalBlocker
        self.settings = settings
        self.widgets = widgets
        self.manual = {}
        self.follow_inspection = settings.value('layers/follow/inspection', True, type=bool)
        for key, widget in widgets.items():
            setting = 'layers/cell_visible' if key == 'cell' else 'layers/manual/' + key
            self.manual[key] = settings.value(setting, widget.isChecked(), type=bool)
        self.mode = 'Follow selection'
        self.context = object()
        self.defaults = frozenset()
        self.overrides = {}
        self.scope = VisualizationScope()
        self._resolved = None
        self._association_token = None
        self._association = None
        self.availability = {key: True for key in widgets}
        for key, widget in widgets.items():
            widget.toggled.connect(lambda value, key=key: self.changed(key, value))

    def changed(self, key, value):
        if self.mode == 'Manual':
            self.manual[key] = value
            setting = 'layers/cell_visible' if key == 'cell' else 'layers/manual/' + key
            self.settings.setValue(setting, value)
        elif key == 'inspection':
            self.follow_inspection = value
            self.settings.setValue('layers/follow/inspection', value)
            self.overrides.pop(key, None)
        elif value == (key in self.defaults):
            self.overrides.pop(key, None)
        else:
            self.overrides[key] = value

    def _set_visible(self, visible):
        for key, widget in self.widgets.items():
            with self._blocker(widget):
                widget.setChecked(visible.get(key, False))

    def set_availability(self, availability):
        """Update rendering prerequisites independently of requested visibility."""
        self.availability = {key: bool(availability.get(key, False)) for key in self.widgets}

    def clear_temporary_overrides(self):
        """Discard Follow selection layer overrides and resolve current defaults again."""
        self.overrides.clear()
        self._resolved = None

    def effective(self, key):
        return self.availability.get(key, False) and self.widgets[key].isChecked()

    def switch(self, mode, snapshot, identity, detection_token=None, image_token=None):
        self.mode = mode
        self.context = object()
        self.overrides.clear()
        self._resolved = None
        if mode == 'Manual':
            self.scope = VisualizationScope()
            self._set_visible(self.manual)
        else:
            self.sync(snapshot, identity, detection_token, image_token)

    def sync(self, snapshot, identity, detection_token=None, image_token=None):
        if self.mode != 'Follow selection':
            return
        if identity is None:
            context = ('overview', image_token)
        elif (snapshot is not None and detection_token is not None
              and identity.kind in ('game', 'unassociated', 'detection')):
            context = (detection_token, identity.kind, identity.index)
        else:
            value = snapshot.resolve(identity) if snapshot is not None else None
            context = (snapshot, identity, id(value) if identity.kind in ('numeric', 'cell') else None)
        resolution_key = (snapshot, identity)
        if context == self.context and resolution_key == self._resolved:
            return
        association = None
        if snapshot is not None and identity is not None and identity.kind in ('game', 'unassociated'):
            association_token = detection_token if detection_token is not None else snapshot
            if self._association_token is not association_token or self._association is None:
                self._association = associate_games(snapshot.result.detections)
                self._association_token = association_token
            association = self._association
        defaults = resolve_visualization(snapshot, identity, association=association)
        if context != self.context:
            self.context = context
            self.overrides.clear()
        self.defaults = defaults.visible
        self.scope = defaults.scope
        self._resolved = resolution_key
        self._set_visible({
            key: (self.follow_inspection if key == 'inspection'
                  else self.overrides.get(key, key in self.defaults))
            for key in self.widgets
        })
