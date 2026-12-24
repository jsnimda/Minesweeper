"""Performance explorer and contextual inspector, separate from recognition selection."""
from dataclasses import dataclass, replace

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (QComboBox, QHeaderView, QLabel, QMenu, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from ..wheel_safe import WheelSafeComboBox
from .performance_data import valid_ms
from .performance_tensors import (is_forward_node, shape_text, subsystem_label,
                                  summarize_tensor_workload, tensor_properties,
                                  tensor_signature_text, workload_totals)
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


def _workload_value(value, derived):
    text = _number(value)
    return f'{text} (derived)' if derived and value is not None else text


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
        totals = workload_totals(node)
        fields = [('Measurement', node.measurement),
                  (('Wall time' if node.share_enabled else 'Duration'), 'Unavailable' if node.duration_ms is None else f'{node.duration_ms:,.3f} ms'),
                  ('Share of parent', 'Unavailable' if node.share(parent) is None else f'{node.share(parent):.1f}%'),
                  ('Model inputs', _workload_value(totals.inputs, totals.inputs_derived)),
                  ('Forward passes', _workload_value(totals.passes, totals.passes_derived))]
        for subsystem, value in totals.subsystem_inputs:
            fields.append((f'{subsystem_label(subsystem)} model inputs',
                           _workload_value(value, value is not None)))
        if node.status is not None:
            fields.append(('Status', node.status))
        fields.insert(0, ('Execution ID', execution_id or 'Unavailable'))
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

        def add_tensor_property_fields(parent_item, metadata, *, occurrences=None, samples=None):
            properties = list(tensor_properties(metadata))
            if occurrences is not None:
                properties.append(('Occurrences', f'{occurrences:,}'))
            if samples is not None:
                properties.append(('Sample total', f'{samples:,}'))
            add_fields(parent_item, [(name, 'Unavailable' if value is None else str(value))
                                     for name, value in properties])

        def add_tensor_group(label, metadata, value=''):
            item = QTreeWidgetItem(self.properties, [label, value])
            item.setToolTip(0, label)
            add_tensor_property_fields(item, metadata)
            item.setExpanded(True)
            return item

        add_fields(self.properties, (*fields, *node.details))
        for measurement in node.measurements:
            add_measurement(self.properties, measurement)
        if show_children:
            for child in node.children:
                add_measurement(self.properties, child, node)

        if is_forward_node(node):
            if node.input_tensors:
                for metadata in node.input_tensors:
                    add_tensor_group(f'Input tensor: {metadata.name}', metadata)
            else:
                add_fields(self.properties, [('Input tensor metadata', 'Unavailable')])
            if node.output_tensors:
                for metadata in node.output_tensors:
                    add_tensor_group(f'Output tensor: {metadata.name}', metadata)
            else:
                add_fields(self.properties, [('Output tensor metadata', 'Unavailable')])
        else:
            workload = summarize_tensor_workload(node)
            if workload.forward_count:
                if not workload.summaries:
                    add_fields(self.properties, [
                        ('Tensor workload', f'Unavailable ({workload.forward_count} forward operation(s))')])
                for role in ('Input', 'Output'):
                    summaries = [summary for summary in workload.summaries if summary.role == role]
                    operations = {summary.operation for summary in summaries}
                    for summary in summaries:
                        label = f'Model {role.lower()} distribution'
                        if len(summaries) > 1:
                            label += f' · {subsystem_label(summary.subsystem)}'
                            if len(operations) > 1:
                                label += f' · {summary.operation_label}'
                        item = QTreeWidgetItem(self.properties, [label, ''])
                        item.setToolTip(0, f'Recorded {role.lower()} tensor signatures from descendant forward operations.')
                        item.setExpanded(True)
                        for group in summary.groups:
                            metadata = group.metadata
                            child = QTreeWidgetItem(item, [
                                metadata.name,
                                f'{shape_text(metadata.shape)} × {group.occurrences:,}',
                            ])
                            child.setToolTip(0, f'{metadata.name} — {tensor_signature_text(metadata)}')
                            child.setToolTip(1, 'Expand for shape, layout, data type, device, '
                                                'elements, logical size and sample totals.')
                            add_tensor_property_fields(child, metadata,
                                                       occurrences=group.occurrences, samples=group.samples)
                            child.setExpanded(False)
                if workload.input_missing_count:
                    add_fields(self.properties, [
                        ('Input tensor metadata coverage',
                         f'{workload.input_metadata_count} / {workload.forward_count} forward operations')])
                if workload.output_missing_count:
                    add_fields(self.properties, [
                        ('Output tensor metadata coverage',
                         f'{workload.output_metadata_count} / {workload.forward_count} forward operations')])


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
        self._trace_execution_ids = {}
        self._timeline = None
        self._history_navigation = None
        self._saved_live = None
        self._inspect_selection = None
        self._selection_enabled = lambda: True
        self.tree.currentItemChanged.connect(self._current_changed)
        self.tree.itemClicked.connect(self._item_clicked)
        self.tree.hide()

    def bind_navigation(self, inspect_selection, selection_enabled):
        self._inspect_selection = inspect_selection
        self._selection_enabled = selection_enabled

    @property
    def historical(self):
        return self._history_navigation is not None

    def enter_history(self, navigate):
        self._saved_live = (
            self._roots, self._traces, self.selected_key,
            {key: item.isExpanded() for key, item in self._items.items()},
            self.tree.verticalScrollBar().value(), self.tree.horizontalScrollBar().value(),
            self._timeline.view_state())
        self._history_navigation = navigate
        self.note.setText('History · lifecycle and measured durations are inclusive. — unavailable.')
        self._live_share_hidden = self.tree.isColumnHidden(2)
        self.tree.setColumnHidden(2, True)

    def update_live(self, roots, traces):
        if self.historical:
            self._saved_live = (roots, traces, *self._saved_live[2:])
        else:
            self.set_executions(roots, traces)

    def leave_history(self):
        roots, traces, key, expansion, vertical, horizontal, view = self._saved_live
        self._history_navigation = self._saved_live = None
        self.note.setText('Host wall timings · — unavailable or unrecorded. Expand operations for details.')
        self.tree.setColumnHidden(2, self._live_share_hidden)
        self.set_executions(roots, traces)
        with QSignalBlocker(self.tree):
            for item_key, expanded in expansion.items():
                if item_key in self._items:
                    self._items[item_key].setExpanded(expanded)
            if key in self._items:
                self.tree.setCurrentItem(self._items[key])
        self.tree.verticalScrollBar().setValue(vertical)
        self.tree.horizontalScrollBar().setValue(horizontal)
        self._timeline.restore_view(view)

    def trace_key(self, identity):
        return self._trace_keys.get(identity)

    def select_key(self, key):
        item = self._items.get(key)
        if item is None:
            with QSignalBlocker(self.tree):
                self.tree.setCurrentItem(None)
            self._display_selection(None)
        else:
            self._reveal_operation(item)

    def _notify_selection(self, *, reveal=False):
        if self.historical:
            node, _, _ = self._nodes.get(self.selected_key, (None, None, None))
            if node is not None:
                self._history_navigation(node, reveal=reveal)
        elif self._inspect_selection is not None:
            self._inspect_selection(reveal=reveal)

    def bind_timeline(self, timeline):
        self._timeline = timeline
        timeline.span_selected.connect(self.select_trace_span)
        timeline.set_traces(self._traces, self._trace_execution_ids)
        self._display_selection(self.tree.currentItem())

    def select_trace_span(self, trace_id, span_id):
        """An explicit timeline action selects and reveals its measured tree node."""
        item = self._items.get(self._trace_keys.get((trace_id, span_id)))
        if item is None or not (self.historical or self._selection_enabled()):
            return
        self._reveal_operation(item)
        self._notify_selection(reveal=True)

    def _reveal_operation(self, item):
        parent = item.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()
        with QSignalBlocker(self.tree):
            self.tree.setCurrentItem(item)
        self.tree.scrollToItem(item)
        self._display_selection(item, reveal=True)

    def _item_clicked(self, item, column):
        if not (self.historical or self._selection_enabled()):
            return
        self._display_selection(item, reveal=True)
        self._notify_selection(reveal=True)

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
        if not (self.historical or self._selection_enabled()):
            with QSignalBlocker(self.tree):
                self.tree.setCurrentItem(previous)
            return
        self._display_selection(current)
        self._notify_selection()

    def _display_selection(self, current, *, reveal=False):
        if self.historical or self._inspect_selection is None:
            self.show_operation(self._key(current))
        if self._timeline is not None:
            node, _, _ = self._nodes.get(self._key(current), (None, None, None))
            if node is not None:
                self._timeline.select_span(node.trace_id, node.span_id, reveal=reveal)
            else:
                self._timeline.select_span()

    def show_operation(self, key):
        node, parent, root = self._nodes.get(key, (None, None, None))
        self.inspector.set_node(node, parent, root.session_execution_id if root is not None else None)
        return node is not None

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
        """Highlight a viewer's producer without changing the inspection target."""
        if not self.historical and reference is not None and (key := self._operation_key(reference)) is not None:
            self._reveal_operation(self._items[key])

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

    def set_executions(self, roots, traces, *, trace_execution_ids=None):
        self._traces = traces
        self._trace_execution_ids = (trace_execution_ids if trace_execution_ids is not None else
                                     {root.trace_id: root.session_execution_id for root in roots
                                      if root.trace_id is not None})
        if self._timeline is not None:
            self._timeline.set_traces(self._traces, self._trace_execution_ids)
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
            totals = workload_totals(node)
            item = QTreeWidgetItem(parent_item, [
                node.label, _number(node.duration_ms, 3), _number(share, 1),
                _workload_value(totals.inputs, totals.inputs_derived),
                _workload_value(totals.passes, totals.passes_derived),
            ])
            item.setData(0, Qt.ItemDataRole.UserRole, key)
            item.setToolTip(0, node.description + (f'\nStatus: {node.status}' if node.status else ''))
            item.setToolTip(1, node.measurement)
            if totals.inputs_derived:
                item.setToolTip(3, 'Derived from descendant forward operations.')
            if totals.passes_derived:
                item.setToolTip(4, 'Derived from descendant forward operations.')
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
