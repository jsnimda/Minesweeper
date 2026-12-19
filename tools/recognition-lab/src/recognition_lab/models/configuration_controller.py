from PySide6.QtCore import QSettings, QSignalBlocker
from PySide6.QtWidgets import QInputDialog, QMessageBox

from .configuration import MODEL_KEYS, checkpoint_path, effective_checkpoint_path, stored_path
from .profiles import ModelProfiles, stored_inference_policy


class ModelConfigurationController:
    def __init__(self, controls, settings, project_root, actions, dialog_parent,
                 operation_available, checkpoint_changed, device_changed,
                 update_device_status, configuration_changed, show_status):
        self.controls = controls
        self.settings = settings
        self.project_root = project_root
        self.actions = actions
        self.dialog_parent = dialog_parent
        self.operation_available = operation_available
        self.checkpoint_changed = checkpoint_changed
        self.device_changed = device_changed
        self.update_device_status = update_device_status
        self.configuration_changed = configuration_changed
        self.show_status = show_status
        self.profiles: ModelProfiles | None = None
        self._checkpoint_identities = {}

    def restore(self):
        self.restore_model_configuration()
        self.profiles = ModelProfiles(self.settings)
        self.refresh_profile_selector()

    def connect_signals(self):
        self.controls.profile_selector.currentIndexChanged.connect(self.switch_profile)
        self.controls.device.currentIndexChanged.connect(self.device_changed)
        self.controls.device.currentIndexChanged.connect(self.configuration_changed)
        self.controls.inference_policy.currentIndexChanged.connect(self.configuration_changed)
        for widget in (self.controls.imgsz, self.controls.conf, self.controls.padding, self.controls.batch_size):
            widget.valueChanged.connect(self.configuration_changed)
        for key in MODEL_KEYS:
            widget = self.controls.checkpoint_field(key)
            self._checkpoint_identities[key] = checkpoint_path(widget.text(), self.project_root)
            widget.textChanged.connect(lambda _text, model=key: self._checkpoint_text_changed(model))
            widget.textChanged.connect(self.configuration_changed)
        for key in MODEL_KEYS:
            self.controls.checkpoint_field(key).textChanged.connect(self.save_model_configuration)
        self.controls.device.currentIndexChanged.connect(self.save_model_configuration)
        self.controls.inference_policy.currentIndexChanged.connect(self.save_model_configuration)
        for widget in (self.controls.imgsz, self.controls.conf, self.controls.padding, self.controls.batch_size):
            widget.valueChanged.connect(self.save_model_configuration)

    def _checkpoint_text_changed(self, key):
        path = checkpoint_path(self.controls.checkpoint_field(key).text(), self.project_root)
        if path != self._checkpoint_identities.get(key):
            self._checkpoint_identities[key] = path
            self.checkpoint_changed(key)

    def normalized_configuration(self, config):
        result = dict(config)
        for key in MODEL_KEYS:
            name = f'{key}/path'
            result[name] = stored_path(result[name], self.project_root)
        return result

    def configured_path(self, key):
        return effective_checkpoint_path(self.controls.checkpoint_field(key).text(), key, self.project_root)

    def model_configuration(self):
        config = {f'{key}/path': stored_path(self.controls.checkpoint_field(key).text(), self.project_root) for key in MODEL_KEYS}
        config.update(device=self.controls.device.currentText(), imgsz=self.controls.imgsz.value(), confidence=self.controls.conf.value(),
                      padding=self.controls.padding.value(), batch_size=self.controls.batch_size.value(),
                      inference_policy=self.controls.inference_policy.currentData())
        return config

    def _set_inference_policy(self, value):
        selector = self.controls.inference_policy
        selector.setCurrentIndex(selector.findData(stored_inference_policy(value)))

    def apply_model_configuration(self, config):
        before = self.model_configuration()
        config = self.normalized_configuration(config)
        widgets = [self.controls.checkpoint_field(key) for key in MODEL_KEYS] + [
            self.controls.device, self.controls.imgsz, self.controls.conf, self.controls.padding,
            self.controls.batch_size, self.controls.inference_policy,
        ]
        blockers = [QSignalBlocker(widget) for widget in widgets]
        try:
            for key in MODEL_KEYS:
                self.controls.checkpoint_field(key).setText(config[f'{key}/path'])
            self.controls.device.setCurrentText(config['device'])
            self._set_inference_policy(config.get('inference_policy'))
            for key, widget in (('imgsz', self.controls.imgsz), ('confidence', self.controls.conf),
                                ('padding', self.controls.padding), ('batch_size', self.controls.batch_size)):
                widget.setValue(config[key])
        finally:
            del blockers
        for key in MODEL_KEYS:
            self._checkpoint_identities[key] = checkpoint_path(config[f'{key}/path'], self.project_root)
            if before[f'{key}/path'] != config[f'{key}/path']:
                self.checkpoint_changed(key)
        if before['device'] != config['device']: self.device_changed()
        self.update_device_status(self.controls.device.currentText())
        self.save_model_configuration()
        self.configuration_changed()

    def profile_is_modified(self):
        ident = self.profiles.selected
        return bool(ident and self.model_configuration() != self.normalized_configuration(self.profiles.profiles[ident]['config']))

    def refresh_profile_selector(self):
        with QSignalBlocker(self.controls.profile_selector):
            self.controls.profile_selector.clear()
            self.controls.profile_selector.addItem('Unnamed configuration', '')
            for ident, entry in self.profiles.profiles.items():
                self.controls.profile_selector.addItem(entry['name'], ident)
            self.controls.profile_selector.setCurrentIndex(max(0, self.controls.profile_selector.findData(self.profiles.selected)))
        self.update_profile_actions()

    def update_profile_actions(self):
        # Applying the startup appearance refreshes actions before profile restoration.
        if self.profiles is None:
            return
        selected = bool(self.profiles.selected)
        modified = self.profile_is_modified()
        idle = self.operation_available()
        self.controls.profile_modified.setText('Modified' if modified else '')
        self.controls.profile_selector.setEnabled(idle)
        self.controls.profile_menu_button.setEnabled(idle)
        for key, enabled in (('profile_save', selected and modified), ('profile_new', True),
                             ('profile_rename', selected), ('profile_revert', selected and modified),
                             ('profile_delete', selected)):
            self.actions[key].setEnabled(idle and enabled)

    def sync_profiles(self):
        self.settings.sync()
        if self.settings.status() != QSettings.Status.NoError:
            self.show_status('Could not save model profiles to settings')

    def ask_profile_name(self, title, initial='', exclude=''):
        while True:
            name, ok = QInputDialog.getText(self.dialog_parent, title, 'Profile name:', text=initial)
            if not ok: return None
            try:
                return self.profiles.validate_name(name, exclude)
            except ValueError as exc:
                QMessageBox.warning(self.dialog_parent, title, str(exc))
                initial = name

    def save_profile(self):
        if not self.operation_available() or not self.profiles.selected: return
        self.profiles.save(self.profiles.selected, self.model_configuration())
        self.sync_profiles(); self.update_profile_actions()

    def new_profile(self):
        if not self.operation_available(): return False
        name = self.ask_profile_name('Save as New Profile')
        if name is None: return False
        ident = self.profiles.create(name, self.model_configuration())
        self.profiles.select(ident)
        self.sync_profiles(); self.refresh_profile_selector()
        return True

    def rename_profile(self):
        ident = self.profiles.selected
        if not self.operation_available() or not ident: return
        name = self.ask_profile_name('Rename Profile', self.profiles.profiles[ident]['name'], ident)
        if name is None: return
        self.profiles.rename(ident, name)
        self.sync_profiles(); self.refresh_profile_selector()

    def revert_profile(self):
        ident = self.profiles.selected
        if not self.operation_available() or not ident or not self.profile_is_modified(): return
        if QMessageBox.question(self.dialog_parent, 'Revert profile', 'Discard changes to the working configuration?',
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes: return
        self.apply_model_configuration(self.profiles.profiles[ident]['config'])

    def delete_profile(self):
        ident = self.profiles.selected
        if not self.operation_available() or not ident: return
        name = self.profiles.profiles[ident]['name']
        if QMessageBox.question(self.dialog_parent, 'Delete profile', f'Delete profile “{name}”?',
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes: return
        self.profiles.delete(ident); self.profiles.select('')
        self.sync_profiles(); self.refresh_profile_selector()

    def confirm_profile_switch(self, unnamed):
        dialog = QMessageBox(self.dialog_parent)
        dialog.setWindowTitle('Switch profile')
        dialog.setText('Save the current working configuration before switching?')
        save = dialog.addButton('Save as New Profile…' if unnamed else 'Save', QMessageBox.ButtonRole.AcceptRole)
        discard = dialog.addButton('Discard', QMessageBox.ButtonRole.DestructiveRole)
        dialog.addButton(QMessageBox.StandardButton.Cancel)
        dialog.exec()
        return 'save' if dialog.clickedButton() is save else 'discard' if dialog.clickedButton() is discard else 'cancel'

    def switch_profile(self, index):
        target = self.controls.profile_selector.itemData(index) or ''
        current = self.profiles.selected
        if target == current: return
        if not self.operation_available():
            self.refresh_profile_selector(); return
        current_config = self.model_configuration()
        needs_confirmation = bool(target and (self.profile_is_modified() if current else
                                  current_config != self.normalized_configuration(self.profiles.profiles[target]['config'])))
        if needs_confirmation:
            choice = self.confirm_profile_switch(not current)
            if choice == 'cancel':
                self.refresh_profile_selector(); return
            if choice == 'save':
                if current: self.save_profile()
                elif not self.new_profile():
                    self.refresh_profile_selector(); return
        if target:
            self.apply_model_configuration(self.profiles.profiles[target]['config'])
        self.profiles.select(target)
        self.sync_profiles(); self.refresh_profile_selector()

    def restore_model_configuration(self):
        for key in MODEL_KEYS:
            value = self.settings.value(f'models/{key}/path')
            if value is not None:
                self.controls.checkpoint_field(key).setText(stored_path(str(value), self.project_root))
        device = self.settings.value('models/device', 'auto', type=str)
        index = self.controls.device.findText(device)
        if index >= 0: self.controls.device.setCurrentIndex(index)
        self._set_inference_policy(self.settings.value('models/inference_policy'))
        for key, widget, value_type in (('imgsz', self.controls.imgsz, int), ('confidence', self.controls.conf, float),
                                        ('padding', self.controls.padding, int), ('batch_size', self.controls.batch_size, int)):
            try:
                value = self.settings.value('models/' + key, widget.value(), type=value_type)
                widget.setValue(value)
            except (TypeError, ValueError):
                pass

    def save_model_configuration(self, *args):
        for key, value in self.model_configuration().items():
            self.settings.setValue('models/' + key, value)
        self.settings.sync()
        if self.settings.status() != QSettings.Status.NoError:
            self.show_status('Could not save model configuration to settings')
