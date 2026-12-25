"""Present a snapshot in the explorer without keeping a second selection."""
from collections.abc import Callable

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem, QTreeWidgetItemIterator

from ..recognition.state import RecognitionSelection, ResultId, SOLVER_KINDS
from .explorer import explorer_items


def _identity(item):
    return item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None


def _expansion_key(identity):
    return None if identity is None else (identity.kind, identity.index, identity.subindex)


def _expand_parents(item):
    parent = item.parent()
    while parent is not None:
        parent.setExpanded(True)
        parent = parent.parent()


class ResultTreeController:
    def __init__(self, tree: QTreeWidget, selection: RecognitionSelection,
                 selection_changed: Callable[[], None], navigate: Callable[[ResultId], None],
                 preserve_overview: Callable[[], bool] = lambda: False,
                 selection_enabled: Callable[[], bool] = lambda: True):
        self.tree = tree
        self.selection = selection
        self.selection_changed = selection_changed
        self.navigate = navigate
        self.preserve_overview = preserve_overview
        self.selection_enabled = selection_enabled
        self.presentation = None
        self._live_identity = None
        self._live_expansion = None
        self._snapshot = None
        self._derived_signature = None
        self._detection_identity = None
        tree.currentItemChanged.connect(self._current_changed)
        tree.itemDoubleClicked.connect(self._double_clicked)

    def _current_changed(self, current, previous):
        if self.presentation is not None:
            self.presentation.select(_identity(current))
            return
        if not self.selection_enabled():
            with QSignalBlocker(self.tree):
                self.tree.setCurrentItem(previous)
            return
        self.selection.select(_identity(current))
        self.selection_changed()

    def _double_clicked(self, item, column):
        if self.presentation is None and self.selection_enabled():
            self.navigate(_identity(item))

    def current_identity(self):
        """Return the selected tree identity, including logical groups."""
        return _identity(self.tree.currentItem())

    def component_labels(self, identity):
        """Use the selected component's displayed game and grid labels."""
        item = self.tree.currentItem()
        if _identity(item) != identity:
            return ()
        labels = []
        while item is not None:
            if _identity(item).kind in ('game', 'detection'):
                labels.append(item.text(0))
            item = item.parent()
        return tuple(reversed(labels))

    def set_presentation(self, presentation):
        if self.presentation is None and presentation is not None:
            self._live_identity = self.current_identity()
            self._live_expansion = self._expanded(_expansion_key)
        self.presentation = presentation
        self.rebuild()

    def _signature(self):
        if self.presentation is not None:
            return self.presentation

        return (self.selection.snapshot,
                tuple((i, id(value)) for i, value in self.selection.numeric_results.items()),
                tuple((identity, id(value), self.selection.solver_evidence(identity))
                      for identity, value in self.selection.cell_results()))

    def refresh(self):
        """Rebuild only when the snapshot or its available results change."""
        if self._signature() != self._derived_signature:
            self.rebuild()

    def _expanded(self, key):
        expanded = {}
        iterator = QTreeWidgetItemIterator(self.tree)
        while iterator.value() is not None:
            item = iterator.value()
            expanded[key(_identity(item))] = item.isExpanded()
            iterator += 1
        return expanded

    def rebuild(self):
        self._derived_signature = self._signature()
        presentation = self.presentation
        previous_snapshot = self._snapshot
        self._snapshot = self.selection.snapshot
        previous_detection_identity = self._detection_identity
        self._detection_identity = self.selection.detection_identity
        selected_item = None
        if (presentation is None and self.selection.selected is not None and
                (self.selection.snapshot is None or self.selection.snapshot.node(self.selection.selected) is None)):
            # Recapture invalidates solver evidence before it reuses the selected grid.
            identity = self.selection.selected
            snapshot = self.selection.snapshot
            fallback = None
            if snapshot is not None and identity.kind in SOLVER_KINDS:
                owner = snapshot.geometry_id(identity.index)
                if owner is not None and owner.snapshot is identity.snapshot[0]:
                    fallback = owner
            self.selection.select(fallback)
        current_identity = self.current_identity()
        if presentation is None and self._live_identity is not None:
            current_identity, self._live_identity = self._live_identity, None
        snapshot = self.selection.snapshot
        if (presentation is None and current_identity is None and previous_snapshot is not None
                and snapshot is not previous_snapshot and self.preserve_overview()
                and self.selection.selected is not None and self.selection.selected.kind == 'detection'):
            self.selection.select(None)
        if (presentation is None and current_identity is not None and current_identity.kind in ('game', 'unassociated')
                and snapshot is not None and snapshot.result.detections
                and previous_detection_identity is not None
                and previous_detection_identity is self.selection.detection_identity):
            token = snapshot.detection_id(0).snapshot
            current_identity = ResultId(token, current_identity.kind, current_identity.index)
            self.selection.select(None)
        key = _expansion_key if presentation is None else lambda identity: identity
        if presentation is None and self._live_expansion is not None:
            expanded, self._live_expansion = self._live_expansion, None
        else:
            expanded = self._expanded(key)

        target = (presentation.selected if presentation is not None
                  else self.selection.selected or current_identity)

        def add_item(parent, data):
            nonlocal selected_item
            item = QTreeWidgetItem(parent, [data.label, data.summary])
            item.setData(0, Qt.ItemDataRole.UserRole, data.identity)
            if data.identity.kind in ('game', 'unassociated'):
                font = item.font(0)
                font.setBold(True)
                item.setFont(0, font)
            item.setToolTip(0, data.label)
            item.setToolTip(1, data.summary)
            if data.identity == target:
                selected_item = item
            for child in data.children:
                add_item(item, child)
            item.setExpanded(expanded.get(key(data.identity),
                                          data.identity.kind in ('overview', 'game', 'unassociated')))

        with QSignalBlocker(self.tree):
            # Detach roots so Qt does not destroy items while Python wrappers
            # still reference them during selection restoration.
            while self.tree.topLevelItemCount():
                self.tree.takeTopLevelItem(self.tree.topLevelItemCount() - 1)
            items = (presentation.items if presentation is not None
                     else explorer_items(self.selection.snapshot, self.selection))
            for data in items:
                add_item(self.tree, data)
            if selected_item is not None:
                _expand_parents(selected_item)
                self.tree.setCurrentItem(selected_item)
                self.tree.scrollToItem(selected_item)

    def sync_selection(self):
        identity = self.presentation.selected if self.presentation is not None else self.selection.selected
        item = None
        if identity is not None:
            iterator = QTreeWidgetItemIterator(self.tree)
            while iterator.value() is not None:
                if _identity(iterator.value()) == identity:
                    item = iterator.value()
                    break
                iterator += 1

        with QSignalBlocker(self.tree):
            self.tree.setCurrentItem(item)
            if item is None:
                self.tree.clearSelection()
            else:
                _expand_parents(item)
                self.tree.scrollToItem(item)
