"""Present a snapshot in the explorer without keeping a second selection."""
from collections.abc import Callable

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem, QTreeWidgetItemIterator

from ..recognition.state import RecognitionSelection, ResultId
from .explorer import explorer_items


def _identity(item):
    return item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None


def _expand_parents(item):
    parent = item.parent()
    while parent is not None:
        parent.setExpanded(True)
        parent = parent.parent()


class ResultTreeController:
    def __init__(self, tree: QTreeWidget, selection: RecognitionSelection,
                 selection_changed: Callable[[], None], navigate: Callable[[ResultId], None]):
        self.tree = tree
        self.selection = selection
        self.selection_changed = selection_changed
        self.navigate = navigate
        tree.currentItemChanged.connect(self._current_changed)
        tree.itemDoubleClicked.connect(self._double_clicked)

    def _current_changed(self, current, previous):
        self.selection.select(_identity(current))
        self.selection_changed()

    def _double_clicked(self, item, column):
        self.navigate(_identity(item))

    def rebuild(self):
        selected_item = None

        def add_item(parent, data):
            nonlocal selected_item
            item = QTreeWidgetItem(parent, [data.label, data.summary])
            item.setData(0, Qt.ItemDataRole.UserRole, data.identity)
            item.setToolTip(0, data.label)
            item.setToolTip(1, data.summary)
            if data.identity == self.selection.selected:
                selected_item = item
            for child in data.children:
                add_item(item, child)
            item.setExpanded(data.identity.kind not in ('preliminary', 'observations'))

        with QSignalBlocker(self.tree):
            self.tree.clear()
            for data in explorer_items(self.selection.snapshot):
                add_item(self.tree, data)
            if selected_item is not None:
                _expand_parents(selected_item)
                self.tree.setCurrentItem(selected_item)
                self.tree.scrollToItem(selected_item)

    def sync_selection(self):
        identity = self.selection.selected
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
