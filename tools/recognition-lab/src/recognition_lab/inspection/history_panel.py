"""Illustrative history browser; it has no connection to live execution state."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QPushButton,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)


from PySide6.QtCore import Signal

from .history_preview import PREVIEW


class HistoryPanel(QWidget):
    """A local-only browser for deterministic example records."""

    record_selected = Signal(object)
    live_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        notice = QLabel('PREVIEW DATA — illustrative records only')
        notice.setWordWrap(True)
        font = notice.font(); font.setBold(True); notice.setFont(font)
        layout.addWidget(notice)
        controls = QHBoxLayout()
        controls.addWidget(QLabel('Execution'))
        self.filter = QComboBox()
        self.filter.addItems(['All', 'Recognition', 'Gameplay'])
        controls.addWidget(self.filter, 1)
        layout.addLayout(controls)
        self.live_button = QPushButton('Return to live')
        layout.addWidget(self.live_button)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabel('History')
        self.tree.setIndentation(12)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        layout.addWidget(self.tree, 1)
        heading = QLabel('Selected item')
        font = heading.font(); font.setBold(True); heading.setFont(font)
        layout.addWidget(heading)
        self.summary = QLabel('Live view · no preview item selected')
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.summary)
        self.items = {}
        self._populate()
        self.filter.currentTextChanged.connect(self._apply_filter)
        self.tree.currentItemChanged.connect(self._selection_changed)
        self.live_button.clicked.connect(self.return_to_live)

    def _item(self, parent, record):
        label = f'{record.name} · {record.id}'
        parts = record.detail.split(' · ')
        suffix = ' · '.join(parts[:2]) if parts[-1].startswith('image ') else record.detail
        item = QTreeWidgetItem(parent, [f'{label} · {suffix}'])
        self.items[record.id] = item
        item.setData(0, Qt.ItemDataRole.UserRole, record.detail)
        item.setData(0, Qt.ItemDataRole.UserRole + 1, record.kind)
        item.setData(0, Qt.ItemDataRole.UserRole + 2, record)
        item.setToolTip(0, f'{label}\n{record.detail}\nPreview data')
        for child in record.children:
            self._item(item, child)
        return item

    def _populate(self):
        for record in PREVIEW:
            session = self._item(self.tree, record)
            session.setText(0, f'{record.name} {record.id}')
            session.setExpanded(True)

    def _apply_filter(self, category):
        current = self.tree.currentItem()
        for index in range(self.tree.topLevelItemCount()):
            session = self.tree.topLevelItem(index)
            visible = False
            for i in range(session.childCount()):
                execution = session.child(i)
                show = category == 'All' or execution.data(0, Qt.ItemDataRole.UserRole + 1) == category
                execution.setHidden(not show)
                visible |= show
                node = current
                while node is not None and node is not execution:
                    node = node.parent()
                if node is execution and not show:
                    self.return_to_live()
            session.setHidden(not visible)

    def _selection_changed(self, current, previous):
        if current is None:
            self.summary.setText('Live view · no preview item selected')
            self.live_requested.emit()
        else:
            self.summary.setText(f'{current.text(0)}\n{current.data(0, Qt.ItemDataRole.UserRole)}')
            record = current.data(0, Qt.ItemDataRole.UserRole + 2)
            self.record_selected.emit(record.id)

    def select_record(self, identity):
        item = self.items.get(identity)
        if item is None:
            return False
        self.filter.setCurrentText('All')
        parent = item.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()
        self.tree.setCurrentItem(item)
        self.tree.scrollToItem(item)
        return True

    def return_to_live(self):
        self.tree.clearSelection()
        self.tree.setCurrentItem(None)
