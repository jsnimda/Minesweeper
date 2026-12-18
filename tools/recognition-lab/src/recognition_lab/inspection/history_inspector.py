"""Read-only properties and reference navigation for preview records."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QLabel, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from .history_preview import META, artifact_properties


class HistoryInspector(QWidget):
    navigate = Signal(str)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        title = QLabel('HISTORICAL PREVIEW · illustrative data')
        title.setWordWrap(True)
        layout.addWidget(title)
        self.properties = QTreeWidget()
        self.properties.setHeaderLabels(['Property', 'Value'])
        self.properties.setColumnWidth(0, 150)
        self.properties.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.properties.itemDoubleClicked.connect(self._navigate)
        layout.addWidget(self.properties)
        hint = QLabel('Double-click a referenced record to navigate.')
        hint.setWordWrap(True)
        layout.addWidget(hint)

    def set_record(self, record, execution, iteration):
        self.properties.clear()
        meta = META[record.id]
        pairs = [('Identity', record.id), ('Type', record.kind), ('Parent execution', execution or 'Unavailable'),
                 ('Parent iteration', iteration or 'Unavailable'), ('Outcome', meta.outcome),
                 ('Duration', meta.duration), ('Image artifact', meta.image or 'Unavailable'),
                 ('Artifact type', record.artifact.value), *artifact_properties(record.id)]
        for name, value in pairs:
            item = QTreeWidgetItem(self.properties, [name, value])
            item.setToolTip(1, value)
            if value in META and name in ('Parent execution', 'Parent iteration', 'Image artifact'):
                self._set_reference(item, value)
        for label, refs in (('Inputs', meta.inputs), ('Outputs', meta.outputs)):
            parent = QTreeWidgetItem(self.properties, [label, '' if refs else 'Unavailable'])
            for ref in refs:
                child = QTreeWidgetItem(parent, ['Record' if ref in META else 'Artifact', ref])
                if ref in META:
                    self._set_reference(child, ref)
            parent.setExpanded(True)

    def _set_reference(self, item, identity):
        item.setData(0, Qt.ItemDataRole.UserRole, identity)
        item.setForeground(1, self.properties.palette().brush(QPalette.ColorRole.Link))
        font = item.font(1); font.setUnderline(True); item.setFont(1, font)
        item.setToolTip(1, f'Double-click to navigate to record {identity}.')

    def _navigate(self, item, column):
        identity = item.data(0, Qt.ItemDataRole.UserRole)
        if identity:
            self.navigate.emit(identity)
