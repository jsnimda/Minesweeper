"""Properties of a recorded work item and its associated artifacts."""
from dataclasses import fields, is_dataclass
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
            if is_dataclass(value): value = {field.name: getattr(value, field.name) for field in fields(value)}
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
        plan = report = None
        if isinstance(record, Operation) and record.name == 'Mouse execution' and state is not None:
            from ..history.gameplay_presentation import gameplay_views, is_gameplay
            if is_gameplay(state):
                view, = gameplay_views(self.repository, state)
                if view.solver is not None:
                    solver = self.repository.store.artifact_producer(view.solver.id)
                    logical_id, _ = self.repository.solver_sources(view.solver.id)
                    if solver is not None:
                        parent = add(self.properties, 'Recorded decision producer', solver.id)
                        parent.setData(0, Qt.ItemDataRole.UserRole, solver.id)
                    refs += (self.repository.store.get(logical_id), view.solver)
        for ref in refs:
            if ref.artifact_type in ('gameplay_plan', 'gameplay_execution_report'):
                try:
                    value = self.repository.payload(ref.id)
                except (KeyError, ValueError):
                    continue
                if isinstance(value, dict):
                    if ref.artifact_type == 'gameplay_plan':
                        plan = value
                    else:
                        report = value
        if plan is not None or report is not None:
            actions = plan.get('actions', ()) if plan else ()
            targets = plan.get('targets', ()) if plan else ()
            outcomes = {entry['index']: entry for entry in report.get('actions', ())} if report else {}
            batch = add(self.properties, 'Mouse batch', {
                'Planned': len(actions) if plan is not None else None,
                'Completed dispatches': len(report['completed']) if report else None,
                'Skipped': len(report['skipped']) if report else None,
                'Failed action': report.get('failed') if report else None,
                'Cancelled': report.get('cancelled') if report else None,
                'Report finished': report.get('finished') if report else None,
                'Possible game effect': report.get('may_have_changed') if report else None,
                'Error': report.get('error') if report else None,
                'Individual outcomes': 'Recorded' if outcomes else 'Unavailable',
                'Dispatch evidence': 'Game acceptance unconfirmed',
            })
            details = add(batch, 'Actions', 'Expand for ordered details')
            for index in sorted(set(range(len(actions))) | outcomes.keys()):
                outcome = outcomes.get(index, {})
                action = actions[index] if index < len(actions) else outcome.get('action', {})
                target = targets[index] if index < len(targets) else {}
                add(details, f"Action {index} · {action.get('kind')} {action.get('cell')}", {
                    'Decision basis': target.get('basis'),
                    'Planned source coordinates': target.get('source_position', outcome.get('source_position')),
                    'Planned desktop coordinates': target.get('desktop_position', outcome.get('planned_desktop')),
                    'Dispatched desktop coordinates': outcome.get('dispatched_desktop'),
                    'Processing began': outcome.get('began'),
                    'Status': outcome.get('status', 'Outcome unavailable'),
                    'Error': outcome.get('error'),
                    'Possible game effect': outcome.get('may_have_changed'),
                })
            batch.setExpanded(True)
        for ref in refs:
            if ref.artifact_type in ('image', 'gameplay_recapture'):
                payload = 'Recorded image' if self.repository.has_payload(ref.id) else None
            elif ref.artifact_type == 'recognition_geometry' and (binding := self.repository.geometry_binding(ref.id)):
                value = self.repository.payload(ref.id)
                payload = {
                    'Producing image': binding.source_id,
                    'Displayed image': binding.display_id,
                    'Detection artifact': binding.detection_id,
                    'Grid count': len(value.grids),
                    'Geometry configuration': value.provenance,
                }
            elif ref.artifact_type == 'recognition_detection' and self.repository.detection_source(ref.id):
                value = self.repository.payload(ref.id)
                payload = {'Producing image': self.repository.detection_source(ref.id),
                           'Detections': value.detections, 'Detection configuration': value.provenance}
            elif ref.artifact_type == 'recognition_numeric' and (sources := self.repository.numeric_sources(ref.id)):
                value = self.repository.payload(ref.id)
                payload = {'Producing image': sources[0], 'Detection artifact': sources[1],
                           'Detection index': value.original_detection_index, 'Recognized text': value.text,
                           'Value': value.value, 'Model load ID': value.recognition.model_id}
            elif ref.artifact_type == 'solver_result' and (binding := self.repository.solver_sources(ref.id)):
                value = self.repository.payload(ref.id)
                payload = {'Logical input artifact': binding[0], 'Cell evidence artifact': binding[1],
                           'Settings': value.settings, 'analysis': value.analysis,
                           'duration_ms': self.repository.solver_duration(ref.id)}
            elif ref.artifact_type == 'recognition_cells' and (sources := self.repository.cell_sources(ref.id)):
                value = self.repository.payload(ref.id)
                payload = {
                    'Producing image': sources[0],
                    'Detection artifact': sources[1],
                    'Geometry artifact': sources[2],
                    'Detection index': value.detection_index,
                    'Model load ID': value.model_id,
                    'Rows': value.board.rows,
                    'Columns': value.board.columns,
                }
            else:
                try: payload = self.repository.payload(ref.id)
                except (KeyError, ValueError): payload = None
            if isinstance(payload, dict) and ref.artifact_type == 'gameplay_execution_report':
                payload = {key: value for key, value in payload.items() if key != 'actions'}
            if isinstance(payload, dict) and ref.artifact_type == 'gameplay_plan':
                payload = {key: value for key, value in payload.items() if key not in ('actions', 'targets')}
            add(self.properties, f'{ref.artifact_type} · {ref.id}', payload)

    def _navigate(self, item, column):
        identity = item.data(0, Qt.ItemDataRole.UserRole)
        if identity:
            self.navigate.emit(identity)
