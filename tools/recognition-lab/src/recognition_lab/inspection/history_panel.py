"""Browser for recorded input contexts and work."""
from PySide6.QtCore import Qt, Signal, QSignalBlocker
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QPushButton,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)
from ..execution import Execution, InputContext, Iteration, Operation


class HistoryPanel(QWidget):
    record_selected = Signal(object)
    live_requested = Signal()
    clear_requested = Signal()

    def __init__(self, repository, parent=None):
        super().__init__(parent)
        self.repository = repository
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        controls = QHBoxLayout()
        controls.addWidget(QLabel('Execution'))
        self.filter = QComboBox()
        self.filter.addItems(['All', 'Recognition', 'Solver', 'Gameplay'])
        controls.addWidget(self.filter, 1)
        layout.addLayout(controls)
        buttons = QHBoxLayout()
        self.live_button = QPushButton('Return to live')
        self.clear_button = QPushButton('Clear History')
        buttons.addWidget(self.live_button); buttons.addWidget(self.clear_button)
        layout.addLayout(buttons)
        self.empty = QLabel('No recorded history.')
        layout.addWidget(self.empty)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabel('History')
        self.tree.setIndentation(12)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        layout.addWidget(self.tree, 1)
        self.summary = QLabel('Live view · no history item selected')
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.summary)
        self.items = {}
        self.filter.currentTextChanged.connect(self._apply_filter)
        self.tree.currentItemChanged.connect(self._selection_changed)
        self.live_button.clicked.connect(self.return_to_live)
        self.clear_button.clicked.connect(self.clear_requested)
        self.refresh()

    @staticmethod
    def category(record):
        if not isinstance(record, Execution):
            return ''
        if record.name == 'solver analysis': return 'Solver'
        if record.name in ('gameplay', 'recapture and analyze'): return 'Gameplay'
        return 'Recognition'

    def refresh(self):
        store = self.repository.store
        selected = self.tree.currentItem()
        selected_id = selected.data(0, Qt.ItemDataRole.UserRole) if selected else None
        expanded = {key for key, item in self.items.items() if item.isExpanded()}
        first = not self.items
        with QSignalBlocker(self.tree):
            self.tree.clear(); self.items = {}
            def add(parent, record):
                if isinstance(record, InputContext):
                    detail = f'{record.source_description} · {record.created_at.isoformat()}'
                    name = 'Input Context'
                else:
                    outcome = f' · {record.outcome.code}' if record.outcome else ''
                    detail = f'{record.status.value}{outcome} · {record.created_at.isoformat()}'
                    name = record.name
                item = QTreeWidgetItem(parent, [f'{name} · {record.id} · {detail}'])
                item.setData(0, Qt.ItemDataRole.UserRole, record.id)
                item.setData(0, Qt.ItemDataRole.UserRole + 1, self.category(record))
                item.setToolTip(0, item.text(0)); self.items[record.id] = item
                for child in store.children(record.id):
                    if isinstance(child, (Execution, Iteration, Operation)):
                        add(item, child)
                item.setExpanded(record.id in expanded or (first and isinstance(record, InputContext)))
            for context in store.children(self.repository.session.id):
                if isinstance(context, InputContext): add(self.tree, context)
            if selected_id in self.items:
                self.tree.setCurrentItem(self.items[selected_id])
        self.empty.setVisible(not self.items)
        self._apply_filter(self.filter.currentText())

    def _apply_filter(self, category):
        for i in range(self.tree.topLevelItemCount()):
            context = self.tree.topLevelItem(i)
            visible = category == 'All'
            for j in range(context.childCount()):
                item = context.child(j)
                show = category == 'All' or item.data(0, Qt.ItemDataRole.UserRole + 1) == category
                item.setHidden(not show); visible |= show
            context.setHidden(not visible)

    def _selection_changed(self, current, previous):
        if current is None:
            self.summary.setText('Live view · no history item selected')
            self.live_requested.emit()
        else:
            self.summary.setText(current.text(0))
            self.record_selected.emit(current.data(0, Qt.ItemDataRole.UserRole))

    def select_record(self, identity):
        item = self.items.get(identity)
        if item is None: return False
        self.filter.setCurrentText('All')
        parent = item.parent()
        while parent is not None:
            parent.setExpanded(True); parent = parent.parent()
        self.tree.setCurrentItem(item)
        if identity in self.items:
            self.tree.scrollToItem(self.items[identity])
        return True

    def return_to_live(self):
        self.tree.clearSelection(); self.tree.setCurrentItem(None)
