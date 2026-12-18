"""Application-local preferences and live appearance preview."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog

from dataclasses import fields

from recognition_lab.viewer.sampling import SamplingConfig

from .appearance import apply_appearance
from .preferences import DEFAULTS, PreferencesDialog


_TOOLBAR_STYLES = {
    'both': Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
    'icons': Qt.ToolButtonStyle.ToolButtonIconOnly,
    'text': Qt.ToolButtonStyle.ToolButtonTextOnly,
}


class PreferencesController:
    def __init__(self, settings, dialog_parent, system_style, set_toolbar_style, refresh_icons):
        self.settings = settings
        self.dialog_parent = dialog_parent
        self.system_style = system_style
        self.set_toolbar_style = set_toolbar_style
        self.refresh_icons = refresh_icons
        self.values = self._read_preferences()

    def _read_preferences(self):
        values = {}
        for key, default in DEFAULTS.items():
            try:
                value = self.settings.value('preferences/' + key, default, type=type(default))
            except (TypeError, ValueError):
                value = default
            if key == 'appearance' and value not in ('system', 'light', 'dark'):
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

    def tooltips_enabled(self):
        return self.values['tooltips']

    def edit_preferences(self):
        dialog = PreferencesDialog(self.values, self.dialog_parent)
        original_appearance = self.values['appearance']

        def preview_appearance():
            apply_appearance(dialog.appearance.currentData(), self.system_style)
            self.refresh_icons()

        dialog.appearance.currentIndexChanged.connect(preview_appearance)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.values = dialog.values()
            for key, value in self.values.items():
                self.settings.setValue('preferences/' + key, value)
            self.apply_preferences()
        else:
            apply_appearance(original_appearance, self.system_style)
            self.refresh_icons()

    def sampling_config(self):
        return SamplingConfig(**{field.name: self.values['sampling_' + field.name]
                                 for field in fields(SamplingConfig)})

    def apply_preferences(self):
        apply_appearance(self.values['appearance'], self.system_style)
        self.set_toolbar_style(_TOOLBAR_STYLES[self.values['toolbar']])
        if hasattr(self.dialog_parent, 'canvas'):
            self.dialog_parent.canvas.set_sampling_config(self.sampling_config())
        self.refresh_icons()
