"""Application appearance and workspace preferences."""
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QFormLayout, QGroupBox, QLabel, QSpinBox, QVBoxLayout)


DEFAULTS = {'appearance': 'system', 'toolbar': 'both',
            'restore_workspace': True, 'tooltips': True, 'auto_load_models': False, 'warm_up_models': True}


class PreferencesDialog(QDialog):
    def __init__(self, preferences, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Preferences')
        layout = QVBoxLayout(self)
        explanation = QLabel('Preferences controls application behavior. Run Configuration controls execution behavior.')
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        form = QFormLayout()
        self.appearance = QComboBox()
        for label, value in [('System', 'system'), ('Light', 'light'), ('Dark', 'dark')]:
            self.appearance.addItem(label, value)
        self.toolbar = QComboBox()
        for label, value in [('Icons and text', 'both'), ('Icons only', 'icons'), ('Text only', 'text')]:
            self.toolbar.addItem(label, value)
        self.restore = QCheckBox('Restore window and dock arrangement on startup')
        self.tooltips = QCheckBox('Show command tooltips')
        self.auto_load_models = QCheckBox('Automatically load models on startup')
        self.warm_up_models = QCheckBox('Warm up models after loading')
        form.addRow('Appearance', self.appearance)
        form.addRow('Toolbar', self.toolbar)
        form.addRow(self.restore)
        form.addRow(self.tooltips)
        form.addRow(self.auto_load_models)
        form.addRow(self.warm_up_models)
        layout.addLayout(form)
        planned = QGroupBox('Planned preferences · illustrative values, not production defaults')
        planned_form = QFormLayout(planned)
        self.workspace_mode = QComboBox(); self.workspace_mode.addItems(['Recognition', 'Solver'])
        self.history_memory_budget = QSpinBox(); self.history_memory_budget.setRange(1, 1048576)
        self.history_memory_budget.setValue(512); self.history_memory_budget.setSuffix(' MiB')
        self.planned_controls = {'Workspace mode': self.workspace_mode,
                                 'History memory budget': self.history_memory_budget}
        for widget in self.planned_controls.values():
            widget.setEnabled(False)
            widget.setProperty('plannedSetting', True)
            widget.setToolTip('Illustrative only, not a production default. This setting is not implemented or saved.')
        planned_form.addRow('Workspace mode', self.workspace_mode)
        planned_form.addRow('History memory budget', self.history_memory_budget)
        layout.addWidget(planned)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel |
                                   QDialogButtonBox.StandardButton.RestoreDefaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(self.restore_defaults)
        layout.addWidget(buttons)
        self.set_preferences(preferences)

    def set_preferences(self, preferences):
        self.appearance.setCurrentIndex(self.appearance.findData(preferences['appearance']))
        self.toolbar.setCurrentIndex(self.toolbar.findData(preferences['toolbar']))
        self.restore.setChecked(preferences['restore_workspace'])
        self.tooltips.setChecked(preferences['tooltips'])
        self.auto_load_models.setChecked(preferences['auto_load_models'])
        self.warm_up_models.setChecked(preferences.get('warm_up_models', True))

    def restore_defaults(self):
        self.set_preferences(DEFAULTS)

    def values(self):
        return {'appearance': self.appearance.currentData(), 'toolbar': self.toolbar.currentData(),
                'restore_workspace': self.restore.isChecked(), 'tooltips': self.tooltips.isChecked(),
                'auto_load_models': self.auto_load_models.isChecked(), 'warm_up_models': self.warm_up_models.isChecked()}
