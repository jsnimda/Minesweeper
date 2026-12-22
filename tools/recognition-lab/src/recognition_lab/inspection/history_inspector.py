"""Properties of a recorded work item and its associated artifacts."""
from dataclasses import asdict, is_dataclass
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget
from ..execution import Execution, InputContext, Iteration, Operation


def artifacts(store, record):
    if isinstance(record, InputContext): return store.initial_artifacts(record.id)
    if isinstance(record, Execution):
        return store.input_artifacts(record.id) + store.execution_output_artifacts(record.id)
    if isinstance(record, Operation): return store.input_artifacts(record.id) + store.output_artifacts(record.id)
    return ()


class HistoryInspector(QWidget):
    navigate = Signal(str)

    def __init__(self, repository):
        super().__init__()
        self.repository = repository
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel('Historical record · read-only'))
        self.properties = QTreeWidget()
        self.properties.setHeaderLabels(['Property', 'Value'])
        self.properties.setColumnWidth(0, 180)
        self.properties.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        layout.addWidget(self.properties)
        self.properties.itemDoubleClicked.connect(self._navigate)

    def set_record(self, record, execution=None, iteration=None, *, state=None):
        self.properties.clear()
        def add(parent, name, value):
            if is_dataclass(value): value = asdict(value)
            if isinstance(value, dict):
                item = QTreeWidgetItem(parent, [str(name), ''])
                for key, child in value.items(): add(item, key, child)
            else:
                text = str(value) if value is not None else 'Unavailable'
                item = QTreeWidgetItem(parent, [str(name), text])
                item.setToolTip(1, text)
            return item
        add(self.properties, 'Identity', record.id)
        add(self.properties, 'Type', type(record).__name__)
        for field in ('name', 'source_type', 'source_description', 'created_at', 'status', 'outcome', 'duration_ns'):
            if hasattr(record, field): add(self.properties, field, getattr(record, field))
        execution = record if isinstance(record, Execution) else None
        if isinstance(record, (Iteration, Operation)):
            execution = self.repository.store.get(record.execution_id)
            parent = add(self.properties, 'Parent execution', execution.id)
            parent.setData(0, Qt.ItemDataRole.UserRole, execution.id)
        if execution is not None:
            add(self.properties, 'Configuration', dict(execution.configuration.values) if execution.configuration else None)
        refs = artifacts(self.repository.store, record)
        if not refs: add(self.properties, 'Artifacts', None)
        present = {ref.artifact_type for ref in refs}
        for kind in ('recognition_detection', 'recognition_geometry', 'recognition_cells',
                     'recognition_numeric', 'solver_input', 'solver_result', 'gameplay_plan',
                     'gameplay_execution_report'):
            if kind not in present:
                add(self.properties, kind, None)
        if state is not None:
            relationships = {}
            for artifact in state.artifacts:
                ref = artifact.reference
                relationships[f'{ref.artifact_type} · {ref.id}'] = {
                    'Relationship': ', '.join(artifact.roles),
                    'Producer': ref.producer_id,
                    'Payload available': artifact.available,
                    'Image provenance': artifact.observation_status,
                    'Recorded observations': ', '.join(artifact.observation_ids) or None,
                    'Supporting artifacts': ', '.join(artifact.supporting_ids) or None,
                }
            if relationships:
                add(self.properties, 'Resolved provenance', relationships)
        for ref in refs:
            if ref.artifact_type in ('image', 'gameplay_recapture'):
                payload = 'Recorded image' if self.repository.has_payload(ref.id) else None
            else:
                try: payload = self.repository.payload(ref.id)
                except (KeyError, ValueError): payload = None
            add(self.properties, f'{ref.artifact_type} · {ref.id}', payload)

    def _navigate(self, item, column):
        identity = item.data(0, Qt.ItemDataRole.UserRole)
        if identity:
            self.navigate.emit(identity)
