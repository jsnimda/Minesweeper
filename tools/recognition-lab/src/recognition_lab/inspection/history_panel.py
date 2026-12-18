"""Illustrative history browser; it has no connection to live execution state."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QPushButton,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)


# Labels and details are deliberately fixed: these are examples, not recorded events.
PREVIEW = (
    ('Session S-001', 'Example session · image IMG-001', (
        ('Recognition', 'Run All · E-001', 'Completed · 840 ms · image IMG-001', (
            ('Recognition · O-001', 'Completed · 800 ms · image IMG-001'),
            ('Validation · O-002', 'Accepted · 40 ms'),)),
        ('Recognition', 'Run All · E-002', 'Completed · 790 ms · image IMG-001', (
            ('Recognition · O-003', 'Completed · 750 ms · image IMG-001'),
            ('Validation · O-004', 'Accepted · 40 ms'),)),
        ('Gameplay', 'Play next step · E-003', 'Completed · 1.2 s', (
            ('Iteration 1 · I-001', 'Completed · 1.2 s', (
                ('Solver analysis · O-005', 'Completed · 90 ms'),
                ('Capture · O-006', 'Intermediate capture · 220 ms'),
                ('Recognition · O-007', 'Completed · 650 ms'),
                ('Capture · O-008', 'Final capture · 240 ms'),)),)),
        ('Gameplay', 'Recapture and analyze · E-004', 'Failed · 1.1 s', (
            ('Recapture · O-009', 'Completed · 250 ms'),
            ('Recognition · O-010', 'Completed · 700 ms'),
            ('Validation · O-011', 'Rejected observation · 150 ms'),)),
        ('Gameplay', 'Timed gameplay · E-005', 'Cancelled · 3.0 s', (
            ('Iteration 1 · I-002', 'Completed · 1.4 s', (
                ('Recognition · O-012', 'Completed · 700 ms'),
                ('Validation · O-013', 'Accepted · 100 ms'),
                ('Solver analysis · O-014', 'Completed · 100 ms'),
                ('Recapture · O-015', 'Completed · 500 ms'),)),
            ('Iteration 2 · I-003', 'Cancelled · 1.6 s', (
                ('Recognition · O-016', 'Completed · 900 ms'),
                ('Solver analysis · O-017', 'Cancelled · 700 ms'),)),)),
    )),
)


class HistoryPanel(QWidget):
    """A local-only browser for deterministic example records."""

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
        self._populate()
        self.filter.currentTextChanged.connect(self._apply_filter)
        self.tree.currentItemChanged.connect(self._selection_changed)
        self.live_button.clicked.connect(self.return_to_live)

    def _item(self, parent, label, detail):
        # Keep the hierarchy readable in a narrow dock; details remain in tooltips.
        parts = detail.split(' · ')
        suffix = ' · '.join(parts[:2]) if parts[-1].startswith('image ') else detail
        item = QTreeWidgetItem(parent, [f'{label} · {suffix}'])
        item.setData(0, Qt.ItemDataRole.UserRole, detail)
        item.setToolTip(0, f'{label}\n{detail}\nPreview data')
        return item

    def _populate(self):
        for label, detail, executions in PREVIEW:
            session = self._item(self.tree, label, detail)
            session.setText(0, label)
            for category, name, outcome, children in executions:
                execution = self._item(session, name, outcome)
                execution.setData(0, Qt.ItemDataRole.UserRole + 1, category)
                for child in children:
                    item = self._item(execution, child[0], child[1])
                    if len(child) == 3:
                        for operation, description in child[2]:
                            self._item(item, operation, description)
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
        else:
            self.summary.setText(f'{current.text(0)}\n{current.data(0, Qt.ItemDataRole.UserRole)}')

    def return_to_live(self):
        self.tree.clearSelection()
        self.tree.setCurrentItem(None)
