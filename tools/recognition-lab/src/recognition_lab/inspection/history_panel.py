"""Browser for recorded input contexts and work."""
from html import escape

from PySide6.QtCore import Qt, Signal, QSignalBlocker
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QPushButton,
                               QStyle, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)
from ..execution import Execution, InputContext, Iteration, Lifecycle, Operation


_EXECUTION_NAMES = {
    'Open Image': 'Open image',
    'all recognition': 'Run All',
    'yolo recognition': 'Detection',
    'geometry recognition': 'Geometry recognition',
    'cell recognition': 'Cell recognition',
    'numeric recognition': 'Numeric recognition',
    'dense inspection': 'Dense inspection',
    'solver analysis': 'Analyze board',
    'gameplay': 'Play next step',
    'recapture and analyze': 'Recapture and analyze',
}

_STATUS_ICONS = {
    Lifecycle.PENDING: QStyle.StandardPixmap.SP_BrowserReload,
    Lifecycle.RUNNING: QStyle.StandardPixmap.SP_MediaPlay,
    Lifecycle.COMPLETED: QStyle.StandardPixmap.SP_FileIcon,
    Lifecycle.FAILED: QStyle.StandardPixmap.SP_MessageBoxCritical,
    Lifecycle.CANCELLED: QStyle.StandardPixmap.SP_MediaStop,
    Lifecycle.SKIPPED: QStyle.StandardPixmap.SP_MediaSkipForward,
}

_SUMMARY_ROLE = Qt.ItemDataRole.UserRole + 2
_LIVE_SUMMARY = 'Live view · no history item selected'


def _presentation(record, context):
    if isinstance(record, InputContext):
        name = record.source_description or record.source_type
    elif isinstance(record, Execution):
        name = _EXECUTION_NAMES.get(record.name, record.name)
    else:
        name = record.name
    readable_id = getattr(record, 'readable_id', None)
    label = f'{name} · {readable_id}' if readable_id else name
    summary = label
    details = [f'Record: {name}']
    if readable_id:
        details.append(f'Readable ID: {readable_id}')
    details.extend([
        f'UUID: {record.id}',
        f'Source: {context.source_description or context.source_type}',
        f'Created: {record.created_at.isoformat()}',
    ])
    if not isinstance(record, InputContext):
        status = record.status.value.capitalize()
        summary = f'{summary} · {status}'
        details.append(f'Lifecycle: {status}')
        if record.outcome:
            outcome = record.outcome.code
            if record.outcome.detail:
                outcome = f'{outcome} ({record.outcome.detail})'
            summary = f'{summary} · Outcome: {record.outcome.code}'
            details.append(f'Outcome: {outcome}')
        if record.started_at is not None:
            details.append(f'Started: {record.started_at.isoformat()}')
        if record.finished_at is not None:
            details.append(f'Finished: {record.finished_at.isoformat()}')
        if record.duration_ns is not None:
            details.append(f'Lifecycle duration: {record.duration_ns / 1e6:.6g} ms')
        if isinstance(record, Operation) and record.occurrence is not None:
            timing = record.occurrence.occurrence
            details.append(f'Measured duration: {timing.duration_ns / 1e6:.6g} ms')
            details.append(f'Measurement recorded: {record.occurrence.recorded_at.isoformat()}')
    return label, summary, '<br>'.join(escape(detail) for detail in details)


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
        self.summary = QLabel(_LIVE_SUMMARY)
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
        expansion = {key: item.isExpanded() for key, item in self.items.items()}
        with QSignalBlocker(self.tree):
            self.tree.clear()
            self.items = {}

            def add(parent, record, context):
                label, summary, tooltip = _presentation(record, context)
                item = QTreeWidgetItem(parent, [label])
                item.setData(0, Qt.ItemDataRole.UserRole, record.id)
                item.setData(0, Qt.ItemDataRole.UserRole + 1, self.category(record))
                item.setData(0, _SUMMARY_ROLE, summary)
                item.setToolTip(0, tooltip)
                if not isinstance(record, InputContext):
                    item.setIcon(0, self.tree.style().standardIcon(_STATUS_ICONS[record.status]))
                    item.setData(0, Qt.ItemDataRole.AccessibleTextRole, summary)
                self.items[record.id] = item
                for child in store.children(record.id):
                    if isinstance(child, (Execution, Iteration, Operation)):
                        add(item, child, context)
                item.setExpanded(expansion.get(record.id, isinstance(record, InputContext)))

            for context in reversed(store.children(self.repository.session.id)):
                if isinstance(context, InputContext):
                    add(self.tree, context, context)
            current = self.items.get(selected_id)
            if current is not None:
                self.tree.setCurrentItem(current)
            self.summary.setText(current.data(0, _SUMMARY_ROLE) if current else _LIVE_SUMMARY)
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
            self.summary.setText(_LIVE_SUMMARY)
            self.live_requested.emit()
        else:
            self.summary.setText(current.data(0, _SUMMARY_ROLE))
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
