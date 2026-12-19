def make_configuration_controller(widget_parent, project):
    """Build an independent settings form and record controller callbacks."""
    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QFormLayout, QWidget

    from recognition_lab.models.configuration import MODEL_KEYS
    from recognition_lab.models.configuration_controller import ModelConfigurationController
    from recognition_lab.models.controls import ModelControls

    parent = QWidget(widget_parent)
    form = QFormLayout(parent)
    keys = ('profile_save', 'profile_new', 'profile_rename', 'profile_revert', 'profile_delete',
            'load_all_models', 'unload_all_models',
            *(f'{verb}_{key}' for key in MODEL_KEYS for verb in ('load', 'unload')))
    actions = {key: QAction(key, parent) for key in keys}
    controls = ModelControls(form, actions, project, lambda field: None)
    settings = QSettings(str(project / 'settings.ini'), QSettings.Format.IniFormat)
    events = []
    controller = ModelConfigurationController(
        controls, settings, project, actions, parent, lambda: True,
        lambda key: events.append(('path', key)), lambda *args: events.append(('device',)),
        lambda device: events.append(('label', device)), lambda *args: events.append(('refresh',)),
        lambda message: events.append(('status', message)))
    return controller, events


def lifecycle_for_test_window(window):
    """Build a lifecycle controller around a lightweight application test double."""
    from pathlib import Path
    from types import SimpleNamespace
    from recognition_lab.models.configuration import effective_checkpoint_path
    from recognition_lab.models.lifecycle_controller import ModelLifecycleController
    from recognition_lab.recognition.pipeline import Settings

    controls = getattr(window, 'model_controls', SimpleNamespace())
    root = Path.cwd()
    configuration = SimpleNamespace(configured_path=lambda key: effective_checkpoint_path(
        controls.checkpoint_field(key).text(), key, root))
    controller = ModelLifecycleController(
        controls, configuration, window.pipeline, root, {}, lambda: Settings(device='cpu'),
        lambda: False, window.operations, lambda: False,
        window.recognition_controller.model_changed, window.recognition_controller.invalidate_model_results,
        window.recognition_controller.models_unloaded,
        window.log_event, lambda: None)
    controller.update_loaded = lambda: window.update_loaded()
    return controller
