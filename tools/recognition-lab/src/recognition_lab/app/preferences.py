"""Application appearance and workspace preferences."""
from dataclasses import fields

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox,
                               QFormLayout, QGroupBox, QLabel, QListWidget,
                               QScrollArea, QSizePolicy, QSplitter, QStackedWidget,
                               QVBoxLayout, QWidget)


from recognition_lab.viewer.sampling import SamplingConfig
from ..wheel_safe import WheelSafeComboBox, WheelSafeDoubleSpinBox, WheelSafeSpinBox


DEFAULTS = {'widget_style': 'system', 'color_scheme': 'system', 'toolbar': 'both',
            'restore_workspace': True, 'tooltips': True, 'auto_load_models': True, 'warm_up_models': True,
            'auto_run_recognition': True, 'annotation_overlap_mode': 'source_relative'}
DEFAULTS.update({f'sampling_{field.name}': getattr(SamplingConfig(), field.name)
                 for field in fields(SamplingConfig)})
WIDGET_STYLES = (('System', 'system'), ('Fusion', 'fusion'))
COLOR_SCHEMES = (('System', 'system'), ('Light', 'light'), ('Dark', 'dark'))
ANNOTATION_OVERLAP_MODES = (('None', 'none'), ('Adaptive', 'source_relative'), ('Strict', 'strict'))
CATEGORIES = ('General', 'Appearance', 'Image Viewer', 'Workspace', 'Recognition')


class PreferencesDialog(QDialog):
    def __init__(self, preferences, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Preferences')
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
        forms = {}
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
            forms[category] = form
        self.categories.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.categories.setCurrentRow(0)
        self.widget_style = WheelSafeComboBox()
        for label, value in WIDGET_STYLES:
            self.widget_style.addItem(label, value)
        self.color_scheme = WheelSafeComboBox()
        for label, value in COLOR_SCHEMES:
            self.color_scheme.addItem(label, value)
        self.toolbar = WheelSafeComboBox()
        for label, value in [('Icons and text', 'both'), ('Icons only', 'icons'), ('Text only', 'text')]:
            self.toolbar.addItem(label, value)
        self.restore = QCheckBox('Restore window and dock arrangement on startup')
        self.tooltips = QCheckBox('Show command tooltips')
        self.auto_load_models = QCheckBox('Automatically load models on startup')
        self.warm_up_models = QCheckBox('Warm up models after loading')
        forms['Appearance'].addRow('Widget style', self.widget_style)
        forms['Appearance'].addRow('Color scheme', self.color_scheme)
        forms['Appearance'].addRow('Toolbar', self.toolbar)
        forms['Workspace'].addRow(self.restore)
        forms['General'].addRow(self.tooltips)
        forms['General'].addRow(self.auto_load_models)
        forms['General'].addRow(self.warm_up_models)
        self.auto_run_recognition = QCheckBox('Automatically run recognition on new images')
        automatic_group = QGroupBox('Automatic recognition')
        QFormLayout(automatic_group).addRow(self.auto_run_recognition)
        forms['Recognition'].addRow(automatic_group)
        sampling_form = forms['Image Viewer']
        self.annotation_overlap_mode = WheelSafeComboBox()
        for label, value in ANNOTATION_OVERLAP_MODES:
            self.annotation_overlap_mode.addItem(label, value)
        annotations_group = QGroupBox('Annotations')
        annotations_form = QFormLayout(annotations_group)
        annotations_form.addRow('Annotation overlap avoidance', self.annotation_overlap_mode)
        sampling_form.addRow(annotations_group)
        self.sampling_downsampling = WheelSafeComboBox()
        self.sampling_upsampling = WheelSafeComboBox()
        self.sampling_moderate_filter = WheelSafeComboBox()
        self.sampling_high_filter = WheelSafeComboBox()
        filters = [('Nearest neighbour', 'nearest'), ('Bilinear', 'bilinear')]
        for label, value in filters[:2] + [('Mipmap (Trilinear)', 'mipmap')]:
            self.sampling_downsampling.addItem(label, value)
        for label, value in filters + [('Adaptive', 'adaptive')]:
            self.sampling_upsampling.addItem(label, value)
        for combo in (self.sampling_moderate_filter, self.sampling_high_filter):
            for label, value in filters:
                combo.addItem(label, value)
        self.sampling_transition_percent = WheelSafeDoubleSpinBox()
        self.sampling_transition_percent.setDecimals(2)
        self.sampling_transition_percent.setRange(100.01, 100000)
        self.sampling_transition_percent.setSuffix('%')
        sampling_form.addRow('Downsampling', self.sampling_downsampling)
        sampling_form.addRow('Upsampling', self.sampling_upsampling)
        self.adaptive_group = QGroupBox('Adaptive upsampling')
        adaptive_form = QFormLayout(self.adaptive_group)
        adaptive_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        adaptive_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        adaptive_form.addRow('Moderate magnification filter', self.sampling_moderate_filter)
        adaptive_form.addRow('High magnification filter', self.sampling_high_filter)
        adaptive_form.addRow('Transition threshold', self.sampling_transition_percent)
        sampling_form.addRow(self.adaptive_group)
        self.pages.widget(CATEGORIES.index('Image Viewer')).widget().setToolTip(
            'Display-only sampling; magnification is measured in physical display pixels per source pixel.')
        self.sampling_downsampling.setToolTip('Mipmap (Trilinear) blends filtered mipmap levels when shrinking.')
        self.sampling_upsampling.currentIndexChanged.connect(self._update_adaptive_controls)
        planned = QGroupBox('Planned preferences · illustrative values, not production defaults')
        planned_form = QFormLayout(planned)
        self.workspace_mode = WheelSafeComboBox(); self.workspace_mode.addItems(['Recognition', 'Solver'])
        self.history_memory_budget = WheelSafeSpinBox(); self.history_memory_budget.setRange(1, 1048576)
        self.history_memory_budget.setValue(512); self.history_memory_budget.setSuffix(' MiB')
        self.planned_controls = {'Workspace mode': self.workspace_mode,
                                 'History memory budget': self.history_memory_budget}
        for widget in self.planned_controls.values():
            widget.setEnabled(False)
            widget.setProperty('plannedSetting', True)
            widget.setToolTip('Illustrative only, not a production default. This setting is not implemented or saved.')
        planned_form.addRow('Workspace mode', self.workspace_mode)
        planned_form.addRow('History memory budget', self.history_memory_budget)
        forms['Workspace'].addRow(planned)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel |
                                   QDialogButtonBox.StandardButton.RestoreDefaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(self.restore_defaults)
        layout.addWidget(buttons)
        self.set_preferences(preferences)

    def _update_adaptive_controls(self):
        self.adaptive_group.setEnabled(self.sampling_upsampling.currentData() == 'adaptive')

    def set_preferences(self, preferences):
        self.widget_style.setCurrentIndex(self.widget_style.findData(preferences['widget_style']))
        self.color_scheme.setCurrentIndex(self.color_scheme.findData(preferences['color_scheme']))
        self.toolbar.setCurrentIndex(self.toolbar.findData(preferences['toolbar']))
        self.restore.setChecked(preferences['restore_workspace'])
        self.tooltips.setChecked(preferences['tooltips'])
        self.auto_load_models.setChecked(preferences['auto_load_models'])
        self.auto_run_recognition.setChecked(preferences.get('auto_run_recognition', DEFAULTS['auto_run_recognition']))
        self.warm_up_models.setChecked(preferences.get('warm_up_models', True))
        self.annotation_overlap_mode.setCurrentIndex(self.annotation_overlap_mode.findData(
            preferences.get('annotation_overlap_mode', DEFAULTS['annotation_overlap_mode'])))
        for name in ('downsampling', 'upsampling', 'moderate_filter', 'high_filter'):
            combo = getattr(self, 'sampling_' + name)
            combo.setCurrentIndex(combo.findData(preferences.get('sampling_' + name, DEFAULTS['sampling_' + name])))
        self.sampling_transition_percent.setValue(preferences.get('sampling_transition_percent', 400))
        self._update_adaptive_controls()

    def restore_defaults(self):
        self.set_preferences(DEFAULTS)

    def values(self):
        return {'widget_style': self.widget_style.currentData(), 'color_scheme': self.color_scheme.currentData(), 'toolbar': self.toolbar.currentData(),
                'restore_workspace': self.restore.isChecked(), 'tooltips': self.tooltips.isChecked(),
                'auto_load_models': self.auto_load_models.isChecked(), 'warm_up_models': self.warm_up_models.isChecked(),
                'auto_run_recognition': self.auto_run_recognition.isChecked(),
                'annotation_overlap_mode': self.annotation_overlap_mode.currentData(),
                **{'sampling_' + name: getattr(self, 'sampling_' + name).currentData()
                   for name in ('downsampling', 'upsampling', 'moderate_filter', 'high_filter')},
                'sampling_transition_percent': self.sampling_transition_percent.value()}
