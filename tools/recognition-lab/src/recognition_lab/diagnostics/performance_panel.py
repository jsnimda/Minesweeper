"""Performance explorer and contextual inspector, separate from recognition selection."""
from dataclasses import dataclass, replace

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (QComboBox, QHeaderView, QLabel, QMenu, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from ..wheel_safe import WheelSafeComboBox
from .performance_data import valid_ms
from .performance_tree import PerformanceNode


@dataclass(frozen=True)
class PerformanceInspection:
    key: tuple
    label: str
    execution_id: str | None
    scope: str
    node: PerformanceNode
    parent: PerformanceNode | None


def _has_timing(node):
    return (valid_ms(node.duration_ms) is not None
            or any(_has_timing(child) for child in node.children + node.measurements))


def _number(value, digits=None):
    if value is None:
        return '—'
    return f'{value:,}' if digits is None else f'{value:,.{digits}f}'


class PerformanceInspector(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.operations = WheelSafeComboBox()
        self.operations.setAccessibleName('Associated operation')
        self.operations.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.operations.currentIndexChanged.connect(self._show_operation)
        layout.addWidget(self.operations)
        self._context = None
        self._inspections = ()
        self._shown = None
        self.title = QLabel(); self.title.setWordWrap(True)
        font = self.title.font(); font.setBold(True); self.title.setFont(font)
        self.description = QLabel(); self.description.setWordWrap(True)
        for label in (self.title, self.description):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            layout.addWidget(label)
        self.properties = QTreeWidget()
        self.properties.setColumnCount(2)
        self.properties.setHeaderLabels(['Property', 'Value'])
        self.properties.header().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.properties.setColumnWidth(0, 180)
        self.properties.setColumnWidth(1, 220)
        layout.addWidget(self.properties, 1)
        self.set_node(None)

    def set_node(self, node, parent=None, execution_id=None):
        self.operations.hide()
        self._show_node(node, parent, execution_id=execution_id)

    def set_context(self, context, inspections):
        if self._context != context or self._inspections != inspections:
            index = self.operations.currentIndex()
            previous = self._inspections[index].key if self._context == context and index >= 0 else None
            self._context, self._inspections = context, inspections
            with QSignalBlocker(self.operations):
                self.operations.clear()
                self.operations.addItems([value.label for value in inspections])
                index = next((i for i, value in enumerate(inspections) if value.key == previous), 0)
                self.operations.setCurrentIndex(index if inspections else -1)
        self.operations.setVisible(len(inspections) > 1)
        self._show_operation(self.operations.currentIndex())

    def _show_operation(self, index):
        if index < 0:
            self._show_node(None)
            return
        value = self._inspections[index]
        self._show_node(value.node, value.parent, execution_id=value.execution_id, scope=value.scope,
                        show_children=value.node.span_id is None)

    def _show_node(self, node, parent=None, *, execution_id=None, scope=None, show_children=False):
        shown = (node, parent, execution_id, scope, show_children)
        if shown == self._shown:
            return
        self._shown = shown
        self.properties.clear()
        self.title.setText(node.label if node is not None else 'Performance')
        self.description.setText(node.description if node is not None else 'Select an operation in the Performance explorer.')
        self.properties.setVisible(node is not None)
        if node is None:
            return
        fields = [('Measurement', node.measurement),
                  ('Wall time', 'Unavailable' if node.duration_ms is None else f'{node.duration_ms:,.3f} ms'),
                  ('Share of parent', 'Unavailable' if node.share(parent) is None else f'{node.share(parent):.1f}%'),
                  ('Model inputs', _number(node.inputs)), ('Forward passes', _number(node.passes))]
        if node.status is not None:
            fields.append(('Status', node.status))
        if execution_id is not None:
            fields.insert(0, ('Execution ID', str(execution_id)))
        if scope is not None:
            fields.insert(1, ('Scope', scope))
        def add_fields(parent_item, values):
            for name, value in values:
                item = QTreeWidgetItem(parent_item, [name, value])
                item.setToolTip(0, name)
                item.setToolTip(1, value)

        def add_measurement(parent_item, measurement, parent_measurement=None):
            time = 'Unavailable' if measurement.duration_ms is None else f'{measurement.duration_ms:,.3f} ms'
            item = QTreeWidgetItem(parent_item, [measurement.label, time])
            item.setToolTip(0, measurement.description)
            share = measurement.share(parent_measurement)
            fields = [('Description', measurement.description), ('Measurement', measurement.measurement),
                      ('Share of parent', 'Unavailable' if share is None else f'{share:.1f}%'),
                      ('Model inputs', _number(measurement.inputs)), ('Forward passes', _number(measurement.passes))]
            if measurement.status is not None:
                fields.append(('Status', measurement.status))
            add_fields(item, (*fields, *measurement.details))
            for child in measurement.children:
                add_measurement(item, child, measurement)

        add_fields(self.properties, (*fields, *node.details))
        for measurement in node.measurements:
            add_measurement(self.properties, measurement)
        if show_children:
            for child in node.children:
                add_measurement(self.properties, child, node)


class PerformancePanel:
    """Owns performance presentation and selection, not recognition state."""
    def __init__(self):
        self.explorer = QWidget()
        layout = QVBoxLayout(self.explorer)
        layout.setContentsMargins(4, 4, 4, 4)
        self.empty = QLabel('No recorded performance measurements.')
        self.empty.setWordWrap(True)
        layout.addWidget(self.empty)
        self.note = QLabel('Host wall timings · — unavailable or unrecorded. Expand operations for details.')
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(5)
        self.tree.setHeaderLabels(['Operation', 'Time (ms)', 'Parent %', 'Inputs', 'Passes'])
        header = self.tree.header()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(False)
        for i, width in enumerate((180, 85, 75, 65, 65)):
            self.tree.setColumnWidth(i, width)
        header.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        header.customContextMenuRequested.connect(self._column_menu)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        layout.addWidget(self.tree, 1)
        self.inspector = PerformanceInspector()
        self._nodes = {}
        self._items = {}
        self._roots = ()
        self._execution_roots = {}
        self._trace_keys = {}
        self._traces = ()
        self._timeline = None
        self._inspector_pages = None
        self.tree.currentItemChanged.connect(self._current_changed)
        self.tree.itemClicked.connect(self._item_clicked)
        self.tree.hide()

    def bind_navigation(self, explorer_tabs, inspector_pages, refresh_inspector, show_inspector):
        self._explorer_tabs = explorer_tabs
        self._inspector_pages = inspector_pages
        self._previous_inspector = None
        self._refresh_inspector = refresh_inspector
        self._show_inspector = show_inspector
        explorer_tabs.currentChanged.connect(self._explorer_changed)

    def bind_timeline(self, timeline):
        self._timeline = timeline
        timeline.span_selected.connect(self.select_trace_span)
        timeline.set_traces(self._traces)
        self._display_selection(self.tree.currentItem())

    def select_trace_span(self, trace_id, span_id):
        """An explicit timeline action selects and reveals its measured tree node."""
        item = self._items.get(self._trace_keys.get((trace_id, span_id)))
        if item is None:
            return
        self._reveal_operation(item, activate=True)

    def _reveal_operation(self, item, *, activate=False):
        parent = item.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()
        self.tree.setCurrentItem(item)
        if activate and self._inspector_pages is not None:
            self._explorer_tabs.setCurrentWidget(self.explorer)
            self._show_inspector()
        self.tree.scrollToItem(item)
        self._display_selection(item, reveal=True)

    def _explorer_changed(self, index):
        if self._explorer_tabs.currentWidget() is self.explorer:
            self._previous_inspector = self._inspector_pages.currentWidget()
            self._refresh_inspector()
        else:
            previous = self._previous_inspector if self._inspector_pages.currentWidget() is self.inspector else None
            self._refresh_inspector(restore=previous)

    def _item_clicked(self, item, column):
        if self._timeline is not None:
            node, _, _ = self._nodes.get(self._key(item), (None, None, None))
            if node is not None and node.trace_id is not None:
                self._timeline.select_span(node.trace_id, node.span_id, reveal=True)
        if self._inspector_pages is not None:
            self._show_inspector()

    def _column_menu(self, position):
        menu = QMenu(self.tree)
        for column in range(1, self.tree.columnCount()):
            action = menu.addAction(self.tree.headerItem().text(column))
            action.setCheckable(True)
            action.setChecked(not self.tree.isColumnHidden(column))
            action.toggled.connect(lambda visible, col=column: self.tree.setColumnHidden(col, not visible))
        menu.exec(self.tree.header().mapToGlobal(position))
        menu.deleteLater()

    @staticmethod
    def _key(item):
        return item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None

    @property
    def selected_key(self):
        return self._key(self.tree.currentItem())

    def _current_changed(self, current, previous):
        self._display_selection(current)
        if self._inspector_pages is not None and self._explorer_tabs.currentWidget() is self.explorer:
            self._refresh_inspector()

    def _display_selection(self, current, *, reveal=False):
        if self._inspector_pages is None or self._explorer_tabs.currentWidget() is self.explorer:
            self.show_selected_operation()
        if self._timeline is not None:
            node, _, _ = self._nodes.get(self._key(current), (None, None, None))
            if node is not None:
                self._timeline.select_span(node.trace_id, node.span_id, reveal=reveal)
            else:
                self._timeline.select_span()

    def show_selected_operation(self):
        node, parent, root = self._nodes.get(self.selected_key, (None, None, None))
        self.inspector.set_node(node, parent, root.session_execution_id if root is not None else None)

    def _operation_key(self, reference):
        root = self._execution_roots.get(reference.execution_id)
        if root is None:
            return None
        if root.trace_id is None and reference.span_id is None:
            return f'/{root.key}'
        key = self._trace_keys.get((root.trace_id, reference.span_id))
        if key is not None and self._nodes[key][2] is root:
            return key

    def select_operation(self, reference):
        """Reveal a viewer's producer in the active Performance explorer."""
        if reference is not None and (key := self._operation_key(reference)) is not None:
            self._reveal_operation(self._items[key])
            if self._inspector_pages is not None:
                self._refresh_inspector(restore=self.inspector)

    def inspection_for(self, reference, path, scope, selection_key):
        """Project a retained operation or one of its explicitly keyed measurements."""
        key = self._operation_key(reference)
        if key is None:
            return None
        operation, parent, root = self._nodes[key]
        if not path:
            if _has_timing(operation):
                return PerformanceInspection(selection_key, operation.label, root.session_execution_id,
                                             scope, operation, parent)
            return None
        measurement = next((node for node in operation.measurements if node.key == path[0]), None)
        if measurement is None:
            return None
        label = measurement.label
        if len(path) == 1 and operation.span_id is not None:
            node = replace(operation, measurements=(measurement,))
        else:
            node, parent = measurement, None
            for key in path[1:]:
                parent = node
                node = next((child for child in parent.children if child.key == key), None)
                if node is None:
                    return None
            label = node.label
        if _has_timing(node):
            return PerformanceInspection(selection_key, label, root.session_execution_id, scope, node, parent)

    def set_executions(self, roots, traces):
        self._traces = traces
        if self._timeline is not None:
            self._timeline.set_traces(self._traces)
        if roots != self._roots:
            self._rebuild(roots)

    def _rebuild(self, roots):
        selected = self.selected_key
        expansion = {key: item.isExpanded() for key, item in self._items.items()}
        scroll = self.tree.verticalScrollBar().value()
        self._nodes.clear(); self._items.clear(); self._trace_keys.clear()
        self._roots = roots
        self._execution_roots = {root.execution_id: root for root in roots if root.execution_id is not None}

        def add(parent_item, parent_node, prefix, node, depth, root):
            key = f'{prefix}/{node.key}'
            share = node.share(parent_node)
            item = QTreeWidgetItem(parent_item, [node.label, _number(node.duration_ms, 3),
                                   _number(share, 1), _number(node.inputs), _number(node.passes)])
            item.setData(0, Qt.ItemDataRole.UserRole, key)
            item.setToolTip(0, node.description + (f'\nStatus: {node.status}' if node.status else ''))
            item.setToolTip(1, node.measurement)
            for column in range(1, 5):
                item.setTextAlignment(column, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if node.status and node.status != 'completed':
                item.setText(0, f'{node.label} [{node.status}]')
            self._nodes[key] = node, parent_node, root
            self._items[key] = item
            if node.trace_id is not None and node.span_id is not None:
                self._trace_keys[node.trace_id, node.span_id] = key
            for child in node.children:
                add(item, node, key, child, depth + 1, root)
            item.setExpanded(expansion.get(key, depth == 0))

        with QSignalBlocker(self.tree):
            self.tree.clear()
            for root in roots:
                add(self.tree, None, '', root, 0, root)
            item = self._items.get(selected)
            if item is None and roots:
                active_trace = self._timeline.active_trace_id if self._timeline is not None else None
                root = next((root for root in roots if active_trace is not None and root.trace_id == active_trace),
                            roots[0])
                item = self._items[f'/{root.key}']
            self.tree.setCurrentItem(item)
            self.tree.verticalScrollBar().setValue(scroll)
        self.empty.setVisible(not roots)
        self.tree.setVisible(bool(roots))
        self._display_selection(item)
