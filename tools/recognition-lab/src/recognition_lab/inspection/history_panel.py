"""Browser for recorded input contexts and work."""
from html import escape

from PySide6.QtCore import Qt, Signal, QSignalBlocker
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QPushButton,
                               QStyle, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)
from ..app.icons import icon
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

_ACQUISITION_EXECUTIONS = {'Open Image', 'Capture Screen', 'Capture Region'}

_STATUS_ICONS = {
    Lifecycle.PENDING: QStyle.StandardPixmap.SP_BrowserReload,
    Lifecycle.RUNNING: QStyle.StandardPixmap.SP_MediaPlay,
    Lifecycle.COMPLETED: QStyle.StandardPixmap.SP_FileIcon,
    Lifecycle.FAILED: QStyle.StandardPixmap.SP_MessageBoxCritical,
    Lifecycle.CANCELLED: QStyle.StandardPixmap.SP_MediaStop,
    Lifecycle.SKIPPED: QStyle.StandardPixmap.SP_MediaSkipForward,
}

_ORDER_KEY = 'history/order'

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
    records_refreshed = Signal()
    live_requested = Signal()
    clear_requested = Signal()

    def __init__(self, repository, parent=None, *, settings=None):
        super().__init__(parent)
        self.repository = repository
        self._settings = settings
        self._newest_first = settings is not None and settings.value(_ORDER_KEY) == 'newest_first'
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        controls = QHBoxLayout()
        controls.addWidget(QLabel('Execution'))
        self.filter = QComboBox()
        self.filter.addItems(['All', 'Acquisition', 'Recognition', 'Solver', 'Gameplay'])
        controls.addWidget(self.filter, 1)
        self.order_button = QToolButton()
        self.order_button.setAutoRaise(True)
        self.update_order_icon()
        self.order_button.clicked.connect(self._toggle_order)
        controls.addWidget(self.order_button)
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
        self._snapshots = ()
        self.inspection_only = False
        self.can_inspect = lambda: True
        self.live_item = QTreeWidgetItem(self.tree, ['Live'])
        self.live_item.setIcon(0, self.tree.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon))
        self.live_item.setToolTip(0, 'Current live workspace')
        self.tree.setCurrentItem(self.live_item)
        self.live_button.setEnabled(False)
        self.filter.currentTextChanged.connect(self._apply_filter)
        self.tree.currentItemChanged.connect(self._selection_changed)
        self.live_button.clicked.connect(self.return_to_live)
        self.clear_button.clicked.connect(self.clear_requested)
        self.refresh()

    @staticmethod
    def category(record):
        if not isinstance(record, Execution):
            return ''
        if record.name in _ACQUISITION_EXECUTIONS:
            return 'Acquisition'
        if record.name == 'solver analysis':
            return 'Solver'
        if record.name in ('gameplay', 'recapture and analyze'):
            return 'Gameplay'
        return 'Recognition'

    def update_order_icon(self):
        current, alternate = ('Newest first', 'Oldest first') if self._newest_first else ('Oldest first', 'Newest first')
        name = 'arrow-up-narrow-wide' if self._newest_first else 'arrow-down-narrow-wide'
        self.order_button.setIcon(icon(name, self.palette()))
        self.order_button.setAccessibleName(f'History order: {current}')
        self.order_button.setToolTip(f'{current} · Click for {alternate.lower()}')

    def _toggle_order(self):
        self._newest_first = not self._newest_first
        if self._settings is not None:
            self._settings.setValue(_ORDER_KEY, 'newest_first' if self._newest_first else 'oldest_first')
        self.update_order_icon()
        self._refresh_tree(reordered=True)

    def refresh(self):
        self._refresh_tree()
        self.records_refreshed.emit()

    def _refresh_tree(self, *, reordered=False):
        store = self.repository.store
        rows = []

        def siblings(parent_id):
            children = store.children(parent_id)
            return reversed(children) if self._newest_first else children

        def visit(record, parent_id, context):
            rows.append((record, parent_id, context))
            for child in siblings(record.id):
                if isinstance(child, (Execution, Iteration, Operation)):
                    visit(child, record.id, context)

        for context in siblings(self.repository.session.id):
            if isinstance(context, InputContext):
                visit(context, None, context)
        # Retain snapshot references so replacement is detectable without comparing payloads.
        snapshots = tuple(record for record, _, _ in rows)
        if not reordered and len(snapshots) == len(self._snapshots) and all(
            record is previous for record, previous in zip(snapshots, self._snapshots)
        ):
            return
        self._snapshots = snapshots

        selected = self.tree.currentItem()
        selected_id = selected.data(0, Qt.ItemDataRole.UserRole) if selected is not None else None
        expansion = {key: item.isExpanded() for key, item in self.items.items()}
        vertical = self.tree.verticalScrollBar()
        horizontal = self.tree.horizontalScrollBar()
        scroll = vertical.value(), horizontal.value()
        with QSignalBlocker(self.tree):
            while self.tree.topLevelItemCount() > 1:
                self.tree.takeTopLevelItem(1)
            self.items = {}
            for record, parent_id, context in rows:
                label, summary, tooltip = _presentation(record, context)
                parent = self.tree if parent_id is None else self.items[parent_id]
                item = QTreeWidgetItem(parent, [label])
                item.setData(0, Qt.ItemDataRole.UserRole, record.id)
                item.setData(0, Qt.ItemDataRole.UserRole + 1, self.category(record))
                item.setData(0, _SUMMARY_ROLE, summary)
                item.setToolTip(0, tooltip)
                if not isinstance(record, InputContext):
                    item.setIcon(0, self.tree.style().standardIcon(_STATUS_ICONS[record.status]))
                    item.setData(0, Qt.ItemDataRole.AccessibleTextRole, summary)
                self.items[record.id] = item
                if isinstance(record, Execution):
                    for link in record.recognition_results:
                        if link.role not in ('before', 'after'):
                            continue
                        identity = (record.id, link.role)
                        label = link.role.capitalize()
                        result_item = QTreeWidgetItem(item, [label])
                        result_item.setData(0, Qt.ItemDataRole.UserRole, identity)
                        result_item.setData(0, _SUMMARY_ROLE, f'{label} · {link.disposition.capitalize()}')
                        self.items[identity] = result_item
            for record, _, _ in rows:
                self.items[record.id].setExpanded(expansion.get(record.id, isinstance(record, InputContext)))
            self._set_visibility(self.filter.currentText())
            current = self.items.get(selected_id)
            if current is None or not self._is_visible(current):
                current = self.live_item
            self.tree.setCurrentItem(current)
            self._update_summary(current)
            self.tree.doItemsLayout()
            vertical.setValue(scroll[0])
            horizontal.setValue(scroll[1])
            if reordered and self.tree.visualItemRect(current).isValid():
                self.tree.scrollToItem(current)
                horizontal.setValue(scroll[1])
        self.empty.setVisible(not self.items)
        if selected_id is not None and current is self.live_item:
            self.live_requested.emit()

    def _set_visibility(self, category):
        for i in range(1, self.tree.topLevelItemCount()):
            context = self.tree.topLevelItem(i)
            visible = category == 'All'
            for j in range(context.childCount()):
                item = context.child(j)
                show = category == 'All' or item.data(0, Qt.ItemDataRole.UserRole + 1) == category
                item.setHidden(not show)
                visible |= show
            context.setHidden(not visible)

    @staticmethod
    def _is_visible(item):
        while item is not None:
            if item.isHidden():
                return False
            item = item.parent()
        return True

    def _apply_filter(self, category):
        previous = self.tree.currentItem()
        with QSignalBlocker(self.tree):
            self._set_visibility(category)
            current = previous if previous is not None and self._is_visible(previous) else self.live_item
            self.tree.setCurrentItem(current)
        if current is not previous:
            self._selection_changed(current, previous)

    def _update_summary(self, item):
        live = item is self.live_item
        self.summary.setText(_LIVE_SUMMARY if live else item.data(0, _SUMMARY_ROLE))
        self.live_button.setEnabled(not live)

    def _selection_changed(self, current, previous):
        if current is None or (
            current is not self.live_item
            and (not self.can_inspect() or not self._is_visible(current))
        ):
            current = self.live_item
            with QSignalBlocker(self.tree):
                self.tree.setCurrentItem(current)
        self._update_summary(current)
        if current is self.live_item:
            if previous is not None and previous is not self.live_item:
                self.live_requested.emit()
        else:
            self.record_selected.emit(current.data(0, Qt.ItemDataRole.UserRole))

    def select_record(self, identity, *, inspection_only=False):
        self.refresh()
        item = self.items.get(identity)
        if item is None:
            return False
        if not self.can_inspect():
            self.return_to_live()
            return False
        if not self._is_visible(item):
            self.filter.setCurrentText('All')
        parent = item.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()
        if inspection_only:
            with QSignalBlocker(self.tree):
                self.tree.setCurrentItem(item)
            self._update_summary(item)
            self.inspection_only = True
            try:
                self.record_selected.emit(identity)
            finally:
                self.inspection_only = False
        else:
            self.tree.setCurrentItem(item)
        current = self.items.get(identity)
        if current is not None and self.tree.currentItem() is current:
            self.tree.scrollToItem(current)
            return True
        return False

    def return_to_live(self):
        self.tree.setCurrentItem(self.live_item)
