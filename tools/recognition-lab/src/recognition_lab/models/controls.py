from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QMenu, QSizePolicy, QToolButton, QWidget)

from grid_geometry.recognition.inference_policy import INFERENCE_POLICIES

from ..wheel_safe import WheelSafeComboBox, WheelSafeDoubleSpinBox, WheelSafeSpinBox
from .configuration import MODEL_KEYS, default_checkpoint_paths, stored_path


class ModelControls:
    """Model configuration controls within the application's settings form."""
    def __init__(self, form, actions, project_root, browse_checkpoint):
        models_group = QGroupBox('Models')
        models_form = QFormLayout(models_group)
        models_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        models_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow(models_group)
        profile_row = QWidget(); profile_layout = QHBoxLayout(profile_row)
        profile_layout.setContentsMargins(0, 0, 0, 0)
        self.profile_selector = WheelSafeComboBox(); self.profile_selector.setToolTip('Select a saved model configuration')
        self.profile_modified = QLabel(); self.profile_modified.setToolTip('Working configuration differs from the saved profile')
        self.profile_menu_button = QToolButton(); self.profile_menu_button.setText('⋯')
        self.profile_menu_button.setToolTip('Manage model profiles')
        menu = QMenu(self.profile_menu_button)
        for key in ('profile_save', 'profile_new', 'profile_rename', 'profile_revert', 'profile_delete'):
            menu.addAction(actions[key])
        self.profile_menu_button.setMenu(menu); self.profile_menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        profile_layout.addWidget(self.profile_selector, 1); profile_layout.addWidget(self.profile_modified); profile_layout.addWidget(self.profile_menu_button)
        models_form.addRow('Profile', profile_row)
        for key, path in default_checkpoint_paths(project_root).items():
            setattr(self, key + '_path', QLineEdit(stored_path(str(path), project_root)))
        self.model_browse_buttons = []
        for key, filename in (('yolo', 'detection.pt'), ('phase', 'geometry.pt'),
                              ('cell', 'cell_recognition.pt'), ('numeric', 'numeric_recognition.pt')):
            guidance = (f'Default checkpoint: {filename}. Relative checkpoint paths are resolved '
                        'against the models directory.')
            if key == 'cell':
                guidance += (' Other cell checkpoints include cell_independent_v1.pt, '
                             'cell_dual_head_v1.pt and cell_board_context_v1.pt; '
                             'smoke checkpoints use the _smoke suffix before .pt.')
            self.checkpoint_field(key).setToolTip(guidance)
        for name, field, key in [('YOLO', self.yolo_path, 'yolo'), ('PhaseGridUNet', self.phase_path, 'phase'),
                                 ('Cell', self.cell_path, 'cell'), ('Numeric', self.numeric_path, 'numeric')]:
            field.setMinimumWidth(0); field.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            row = QWidget(); layout = QHBoxLayout(row); layout.setContentsMargins(0,0,0,0); layout.addWidget(field, 1)
            browse = QToolButton(); browse.setText('…'); browse.clicked.connect(lambda checked=False, f=field: browse_checkpoint(f)); layout.addWidget(browse)
            self.model_browse_buttons.append(browse)
            for verb in ('load', 'unload'):
                action = actions[f'{verb}_{key}']
                button = QToolButton(); button.setDefaultAction(action); button.setText(verb.title())
                button.setAccessibleName(action.text()); button.setToolTip(action.toolTip())
                action.changed.connect(lambda b=button, label=verb.title(): b.setText(label))
                layout.addWidget(button)
            models_form.addRow(name, row)
        self.loaded = QLabel('No models loaded'); self.loaded.setWordWrap(True)
        self.loaded.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        models_form.addRow('Status', self.loaded)
        models_form.addRow(actions['load_all_models'].text(), self.action_button(actions['load_all_models']))
        models_form.addRow(actions['unload_all_models'].text(), self.action_button(actions['unload_all_models']))
        inference_group = QGroupBox('Inference settings')
        inference_form = QFormLayout(inference_group)
        inference_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        inference_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow(inference_group)
        self.device = WheelSafeComboBox(); self.device.addItems(['auto','cpu','mps','cuda']); inference_form.addRow('Device', self.device)
        self.imgsz = self.spin(1280, 32, 8192); inference_form.addRow('YOLO image size', self.imgsz)
        self.conf = WheelSafeDoubleSpinBox(); self.conf.setRange(0,1); self.conf.setSingleStep(.05); self.conf.setValue(.25); inference_form.addRow('Confidence', self.conf)
        self.padding = self.spin(0, 0, 2000); inference_form.addRow('Initial search padding (px)', self.padding)
        self.batch_size = self.spin(8, 1, 128); inference_form.addRow('Geometry inference batch size', self.batch_size)
        self.inference_policy = WheelSafeComboBox()
        for policy, label in INFERENCE_POLICIES.items():
            self.inference_policy.addItem(label, policy)
        self.inference_policy.setToolTip(
            'Both methods use the compact boundary-first geometry recognizer.\n'
            'Full tiles covers the complete expanded detection region.\n'
            'Sparse tiles uses at most five initial observations, with additional '
            'directional retries when required.')
        inference_form.addRow('Geometry inference method', self.inference_policy)
        self.film_surface_context = QCheckBox('Enable FiLM surface board context')
        self.film_surface_context.setChecked(True)
        self.film_surface_context.setToolTip('Disable to classify FiLM surface features locally for diagnostic comparison.')
        inference_form.addRow('Cell recognition settings', self.film_surface_context)
        self.settings_status = QLabel(); self.settings_status.setWordWrap(True)
        self.settings_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow('Completed runs', self.settings_status)
        self.cell_status = QLabel('No cell recognition result.'); self.cell_status.setWordWrap(True)
        form.addRow('Cell recognition', self.cell_status)

    def checkpoint_field(self, key):
        if key not in MODEL_KEYS:
            raise KeyError(key)
        return getattr(self, key + '_path')

    def set_enabled(self, enabled):
        for widget in (*(self.checkpoint_field(key) for key in MODEL_KEYS),
                       self.device, self.imgsz, self.conf, self.padding, self.batch_size, self.inference_policy, self.film_surface_context,
                       *self.model_browse_buttons):
            widget.setEnabled(enabled)

    @staticmethod
    def spin(value, low, high):
        widget = WheelSafeSpinBox(); widget.setRange(low, high); widget.setValue(value); return widget

    @staticmethod
    def action_button(action):
        button = QToolButton()
        button.setDefaultAction(action)
        return button
