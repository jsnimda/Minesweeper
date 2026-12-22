"""Categorized configuration shell and nonfunctional planned-setting previews."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QDialog, QFormLayout, QGroupBox,
                               QLabel, QListWidget, QPushButton, QScrollArea,
                               QSizePolicy, QSplitter, QStackedWidget,
                               QVBoxLayout, QWidget)


from ..execution.evidence import RecordingPolicy
from ..wheel_safe import WheelSafeComboBox, WheelSafeSpinBox


EVIDENCE_POLICY_SETTING = 'history/recognition_evidence_policy'


CATEGORIES = ('Capture', 'Recognition', 'Validation', 'Solver', 'Gameplay', 'History', 'Performance')


class ConfigurationDialog(QDialog):
    """Modeless container; functional controls retain their original bindings."""

    def __init__(self, parent, actions, open_solver_settings):
        super().__init__(parent)
        self.setWindowTitle('Run Configuration')
        self.resize(760, 620)
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.categories = QListWidget()
        self.categories.addItems(CATEGORIES)
        self.categories.setMinimumWidth(105)
        self.categories.setMaximumWidth(190)
        self.pages = QStackedWidget()
        splitter.addWidget(self.categories); splitter.addWidget(self.pages)
        splitter.setSizes([135, 625]); splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)
        self.forms = {}
        self.planned_controls = {}
        for category in CATEGORIES:
            page = QWidget()
            page_layout = QVBoxLayout(page)
            heading = QLabel(category)
            font = heading.font(); font.setBold(True); heading.setFont(font)
            page_layout.addWidget(heading)
            form = QFormLayout()
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            page_layout.addLayout(form)
            page_layout.addStretch()
            scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(page)
            scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self.pages.addWidget(scroll)
            self.forms[category] = form
        self.categories.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.categories.setCurrentRow(0)

        self._note('Capture', 'Full-source capture and manually selected regions are available from the Capture actions.')
        self._note('Recognition', 'Full-board and selected-cell recognition are available. Frame continuation can reuse compatible geometry.')
        self._note('Validation', 'Geometry validation and solver consistency checks run where applicable; the policies below are not configurable.')
        for category in ('Solver', 'Gameplay'):
            self._note(category, 'Current solver and gameplay settings are in the Solver tab of Inspection.')
            button = QPushButton('Open Solver settings')
            button.clicked.connect(open_solver_settings)
            self.forms[category].addRow(button)
        self._note('Solver', 'The current solver backend is Python. Analysis mode, mine count and node budget are in the Solver tab.')
        self._note('Gameplay', 'Single-step play, auto-flag and click / capture delays are configured in the Solver tab.')
        self._add_history_policy(parent.app_settings, parent.history_recorder)
        self._note('Performance', 'Retained recognition and solver execution traces are recorded automatically when available.')

    def _add_history_policy(self, settings, recorder):
        descriptions = {
            RecordingPolicy.ESSENTIAL: 'Record observations, recognition results, solver decisions and execution evidence.',
            RecordingPolicy.DETAILED: 'Additionally request prepared model inputs, extraction metadata and recognition diagnostics.',
            RecordingPolicy.FULL: 'Additionally request available original dense model predictions, with potentially higher memory consumption.',
        }
        self.evidence_policy = combo = WheelSafeComboBox()
        description = QLabel()
        description.setWordWrap(True)
        for policy in RecordingPolicy:
            combo.addItem(policy.value.title(), policy.value)
        initial = RecordingPolicy.from_preference(settings.value(EVIDENCE_POLICY_SETTING))
        recorder.recognition_evidence_policy = initial
        combo.setCurrentIndex(combo.findData(initial.value))
        description.setText(descriptions[initial])

        def apply(index):
            policy = RecordingPolicy(combo.itemData(index))
            recorder.recognition_evidence_policy = policy
            settings.setValue(EVIDENCE_POLICY_SETTING, policy.value)
            description.setText(descriptions[policy])

        combo.currentIndexChanged.connect(apply)
        self.forms['History'].addRow('Recognition evidence recording', combo)
        self.forms['History'].addRow(description)
        self._note('History', 'Changes apply to subsequent executions and leave existing History intact. '
                   'Additional retention for Detailed and Full is planned. '
                   'Explicit Inspect prediction continues to record its diagnostic evidence at every level.')

    def _note(self, category, text):
        label = QLabel(text); label.setWordWrap(True)
        self.forms[category].addRow(label)

    def add_planned_settings(self):
        # These widgets are never read, connected, or persisted.
        self._planned('Capture', [
            ('Capture region', 'combo', ('Full source', 'Entire grid', 'Bounded region', 'Multiple regions', 'Adaptive')),
            ('Capture during clicks', 'check', ()), ('Region padding', 'spin', (0, 100, 1, ' cell')),
            ('Full-capture fallback', 'check', ())])
        self._planned('Recognition', [
            ('Recognition scope', 'combo', ('Full board', 'Changed cells', 'Captured region')),
            ('Future recognition batch size', 'spin', (1, 4096, 128, ' inputs')),
            ('Automatic geometry reuse policy', 'check', ())])
        self._planned('Validation', [
            ('Configurable semantic validation', 'check', ()), ('Zero expansion checks', 'check', ()),
            ('State transition checks', 'check', ()), ('Clicked-cell checks', 'check', ()),
            ('Configurable constraint consistency', 'check', ()), ('Maximum recapture retries', 'spin', (0, 100, 3, ' retries')),
            ('Retry delay', 'spin', (0, 60000, 30, ' ms'))])
        self._planned('Solver', [('Solver backend', 'combo', ('Python', 'Rust')),
                                 ('Probability method', 'combo', ('Auto', 'Local', 'Global', 'Prior-weighted local'))])
        self._planned('Gameplay', [
            ('Gameplay execution', 'combo', ('Single step', 'Iteration-limited', 'Time-limited', 'Continuous')),
            ('Iteration limit', 'spin', (1, 1000000, 10, ' iterations')),
            ('Execution time limit', 'spin', (1, 86400, 10, ' s')),
            ('Invalid-observation stopping policy', 'combo', ('Stop', 'Continue'))])
        self._planned('History', [
            ('Enable history recording', 'check', ()),
            ('Image storage', 'combo', ('Lossless WebP', 'PNG', 'Raw')),
            ('Deduplication', 'check', ()), ('Checkpoint interval', 'spin', (1, 1000000, 50, ' captures'))])
        self._planned('Performance', [
            ('Configurable execution timeline recording', 'check', ()),
            ('Additional detailed instrumentation', 'check', ())])

    def _planned(self, category, settings):
        group = QGroupBox('Planned settings · illustrative values, not production defaults')
        form = QFormLayout(group)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        for label, kind, values in settings:
            if kind == 'combo':
                widget = WheelSafeComboBox(); widget.addItems(values)
            elif kind == 'spin':
                minimum, maximum, example, suffix = values
                widget = WheelSafeSpinBox(); widget.setRange(minimum, maximum)
                widget.setValue(example); widget.setSuffix(suffix)
            else:
                widget = QCheckBox()
            widget.setEnabled(False)
            widget.setProperty('plannedSetting', True)
            widget.setToolTip('Illustrative only, not a production default. This setting is not implemented or saved.')
            form.addRow(label, widget)
            self.planned_controls[(category, label)] = widget
        self.forms[category].addRow(group)
