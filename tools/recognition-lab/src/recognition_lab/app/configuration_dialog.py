"""Categorized configuration shell and nonfunctional planned-setting previews."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QGroupBox,
                               QLabel, QListWidget, QPushButton, QScrollArea,
                               QSizePolicy, QSpinBox, QSplitter, QStackedWidget, QToolButton,
                               QVBoxLayout, QWidget)


CATEGORIES = ('General', 'Capture', 'Recognition', 'Validation', 'Solver', 'Gameplay', 'History', 'Performance')


class ConfigurationDialog(QDialog):
    """Modeless container; functional controls retain their original bindings."""

    def __init__(self, parent, actions, open_solver_settings):
        super().__init__(parent)
        self.setWindowTitle('Configuration')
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
        layout.addWidget(splitter)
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

        self._note('General', 'Appearance, toolbar, startup and workspace preferences use their existing Apply / Cancel dialog.')
        preferences = QToolButton(); preferences.setDefaultAction(actions['preferences'])
        preferences.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.forms['General'].addRow(preferences)
        self._planned('General', [('Workspace mode', 'combo', ('Recognition workspace', 'Solver workspace'))])

        self._note('Capture', 'Full-source capture and manually selected regions are available from the Capture actions.')
        self._note('Recognition', 'Full-board and selected-cell recognition are available. Frame continuation can reuse compatible geometry.')
        self._note('Validation', 'Geometry validation and solver consistency checks run where applicable; the policies below are not configurable.')
        for category in ('Solver', 'Gameplay'):
            self._note(category, 'Current solver and gameplay settings remain in the Solver dock and take effect as before.')
            button = QPushButton('Open Solver dock settings')
            button.clicked.connect(open_solver_settings)
            self.forms[category].addRow(button)
        self._note('Solver', 'The current solver backend is Python. Analysis mode, mine count and node budget are in the Solver dock.')
        self._note('Gameplay', 'Single-step play, auto-flag and click / capture delays are configured in the Solver dock.')
        self._note('History', 'History records and images currently shown in the Explorer are illustrative preview data.')
        self._note('Performance', 'Retained recognition and solver execution traces are recorded automatically when available.')

    def _note(self, category, text):
        label = QLabel(text); label.setWordWrap(True)
        self.forms[category].addRow(label)

    def add_planned_settings(self):
        # These widgets are never read, connected, or persisted.
        self._planned('Capture', [
            ('Automatic capture scope', 'combo', ('Entire grid', 'Bounded region', 'Multiple regions', 'Adaptive capture')),
            ('Capture during clicks', 'check', ()), ('Region padding', 'spin', ()),
            ('Full-capture fallback', 'check', ())])
        self._planned('Recognition', [
            ('Automatic recognition scope', 'combo', ('Captured region',)),
            ('Automatic geometry reuse policy', 'check', ())])
        self._planned('Validation', [
            ('Configurable semantic validation', 'check', ()), ('Zero expansion checks', 'check', ()),
            ('State transition checks', 'check', ()), ('Clicked-cell checks', 'check', ()),
            ('Configurable constraint consistency', 'check', ()), ('Recapture retry limit', 'spin', ()),
            ('Recapture retry delay (ms)', 'spin', ())])
        self._planned('Solver', [('Alternative solver backend', 'combo', ('Rust',)),
                                 ('Prior-weighted local probability', 'check', ())])
        self._planned('Gameplay', [
            ('Execution limit', 'combo', ('Iteration-limited', 'Time-limited', 'Continuous')),
            ('Invalid-observation stopping policy', 'combo', ('Stop', 'Continue'))])
        self._planned('History', [
            ('Enable history recording', 'check', ()), ('Recording detail', 'combo', ('Summary', 'Detailed')),
            ('Image storage', 'combo', ('Lossless WebP', 'PNG', 'Raw')),
            ('Deduplication', 'check', ()), ('Memory budget (MB)', 'spin', ()),
            ('Checkpoint interval', 'spin', ())])
        self._planned('Performance', [
            ('Configurable execution timeline recording', 'check', ()),
            ('Additional detailed instrumentation', 'check', ())])

    def _planned(self, category, settings):
        group = QGroupBox('Planned settings · not available')
        form = QFormLayout(group)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        for label, kind, values in settings:
            if kind == 'combo':
                widget = QComboBox(); widget.addItems(values)
            elif kind == 'spin':
                widget = QSpinBox(); widget.setRange(0, 1000000)
            else:
                widget = QCheckBox()
            widget.setEnabled(False)
            widget.setProperty('plannedSetting', True)
            widget.setToolTip('Illustrative only. This setting is not implemented or saved.')
            form.addRow(label, widget)
            self.planned_controls[(category, label)] = widget
        self.forms[category].addRow(group)
