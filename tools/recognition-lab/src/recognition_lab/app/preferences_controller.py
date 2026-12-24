"""Application-local preferences and live preview."""
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QDialog

from dataclasses import fields

from recognition_lab.viewer.sampling import SamplingConfig

from .appearance import apply_appearance
from .preferences import COLOR_SCHEMES, WIDGET_STYLES, DEFAULTS, PreferencesDialog


_TOOLBAR_STYLES = {
    'both': Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
    'icons': Qt.ToolButtonStyle.ToolButtonIconOnly,
    'text': Qt.ToolButtonStyle.ToolButtonTextOnly,
}


class PreferencesController:
    def __init__(self, settings, dialog_parent, system_style, set_toolbar_style, refresh_icons, *, persistence_changed=lambda enabled: None):
        self.settings = settings
        self.dialog_parent = dialog_parent
        self.system_style = system_style
        self.set_toolbar_style = set_toolbar_style
        self.refresh_icons = refresh_icons
        self.persistence_changed = persistence_changed
        self.values = self._read_preferences()
        self._dialog = None

    def _read_preferences(self):
        values = {}
        legacy = {
            'system': ('system', 'system'), 'system_light': ('system', 'light'),
            'system_dark': ('system', 'dark'), 'fusion': ('fusion', 'system'),
            'light': ('fusion', 'light'), 'dark': ('fusion', 'dark'),
        }.get(self.settings.value('preferences/appearance'), ('system', 'system'))
        for key, default in DEFAULTS.items():
            try:
                fallback = dict(zip(('widget_style', 'color_scheme'), legacy)).get(key, default)
                value = self.settings.value('preferences/' + key, fallback, type=type(default))
            except (TypeError, ValueError):
                value = default
            if key in ('widget_style', 'color_scheme') and value not in {item[1] for item in (WIDGET_STYLES if key == 'widget_style' else COLOR_SCHEMES)}:
                value = default
            if key == 'toolbar' and value not in _TOOLBAR_STYLES:
                value = default
            if key in ('sampling_upsampling', 'sampling_moderate_filter', 'sampling_high_filter') and value == 'antialiased_nearest':
                value = 'bilinear'
            values[key] = value
        # Validate each stored setting independently so one invalid entry does not
        # discard the other preferences.
        for field in fields(SamplingConfig):
            key = 'sampling_' + field.name
            try:
                SamplingConfig(**{field.name: values[key]})
            except (ValueError, TypeError):
                values[key] = DEFAULTS[key]
        return values

    def auto_load_models(self):
        return self.values['auto_load_models']

    def warm_up_models(self):
        return self.values['warm_up_models']

    def restore_workspace_enabled(self):
        return self.values['restore_workspace']

    def preserve_run_all_enabled(self):
        return self.values['preserve_run_all']

    def tooltips_enabled(self):
        return self.values['tooltips']

    def _create_dialog(self):
        dialog = PreferencesDialog(self.values, self.dialog_parent)

        def preview_appearance():
            apply_appearance(dialog.widget_style.currentData(), dialog.color_scheme.currentData(), self.system_style)
            self.refresh_icons()

        dialog.widget_style.currentIndexChanged.connect(preview_appearance)
        dialog.color_scheme.currentIndexChanged.connect(preview_appearance)
        dialog.toolbar.currentIndexChanged.connect(
            lambda: self.set_toolbar_style(_TOOLBAR_STYLES[dialog.toolbar.currentData()]))
        return dialog

    def edit_preferences(self):
        if self._dialog is None:
            self._dialog = self._create_dialog()
        dialog = self._dialog
        if dialog.isVisible():
            dialog.raise_()
            dialog.activateWindow()
            return

        # Reload effective values without previewing changes or moving categories.
        with (QSignalBlocker(dialog.widget_style), QSignalBlocker(dialog.color_scheme),
              QSignalBlocker(dialog.toolbar)):
            dialog.set_preferences(self.values)
        original_appearance = (self.values['widget_style'], self.values['color_scheme'])
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        if accepted:
            previous = self.preserve_run_all_enabled()
            self.values = dialog.values()
            for key, value in self.values.items():
                self.settings.setValue('preferences/' + key, value)
            self.apply_preferences()
            if self.preserve_run_all_enabled() != previous:
                self.settings.sync()
                self.persistence_changed(self.preserve_run_all_enabled())
        else:
            apply_appearance(*original_appearance, self.system_style)
            self.set_toolbar_style(_TOOLBAR_STYLES[self.values['toolbar']])
            self.refresh_icons()

    def close_dialog(self):
        if self._dialog is not None and self._dialog.isVisible():
            self._dialog.close()

    def sampling_config(self):
        return SamplingConfig(**{field.name: self.values['sampling_' + field.name]
                                 for field in fields(SamplingConfig)})

    def apply_preferences(self):
        apply_appearance(self.values['widget_style'], self.values['color_scheme'], self.system_style)
        self.set_toolbar_style(_TOOLBAR_STYLES[self.values['toolbar']])
        if hasattr(self.dialog_parent, 'canvas'):
            self.dialog_parent.canvas.set_sampling_config(self.sampling_config())
        self.refresh_icons()
