from PySide6.QtCore import QSettings
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QFormLayout, QWidget

from recognition_lab.models.configuration_controller import ModelConfigurationController
from recognition_lab.models.controls import ModelControls


def make_controller(tmp_path):
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    form = QFormLayout(parent)
    keys = ('profile_save', 'profile_new', 'profile_rename', 'profile_revert', 'profile_delete',
            'load_all_models', 'unload_all_models', *(f'{verb}_{key}' for key in ('yolo', 'phase', 'cell', 'numeric') for verb in ('load', 'unload')))
    actions = {key: QAction(key, parent) for key in keys}
    controls = ModelControls(form, actions, tmp_path, lambda field: None)
    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    events = []
    controller = ModelConfigurationController(controls, settings, tmp_path, actions, parent,
        lambda: True, lambda key: events.append(('path', key)), lambda *args: events.append(('device',)),
        lambda device: events.append(('label', device)), lambda *args: events.append(('refresh',)),
        lambda message: events.append(('status', message)))
    return app, parent, controller, events


def test_controller_restore_paths_and_signal_order(tmp_path):
    app, parent, controller, events = make_controller(tmp_path)
    try:
        controller.settings.setValue('models/yolo/path', 'models/missing.pt')
        controller.settings.setValue('models/phase/path', str(tmp_path.parent / 'external.pt'))
        controller.restore()
        assert not events
        assert controller.configured_path('yolo') == tmp_path / 'models/missing.pt'
        assert controller.configured_path('phase') == tmp_path.parent / 'external.pt'
        assert controller.configured_path('cell') is None and controller.configured_path('numeric') is None
        controller.connect_signals()
        controller.controls.yolo_path.setText('other.pt')
        assert events == [('path', 'yolo'), ('refresh',)]
        assert controller.settings.value('models/yolo/path') == 'other.pt'
        events.clear()
        config = controller.model_configuration()
        config.update({'phase/path': 'models/phase.pt', 'device': 'cpu', 'imgsz': 640})
        signals = []
        controller.controls.phase_path.textChanged.connect(lambda *_: signals.append(True))
        controller.apply_model_configuration(config)
        assert not signals
        assert events == [('path', 'phase'), ('device',), ('label', 'cpu'), ('refresh',)]
        assert controller.settings.value('models/phase/path') == 'models/phase.pt'
        assert controller.settings.value('models/imgsz', type=int) == 640
    finally:
        parent.close(); app.processEvents()


def test_controller_write_errors_and_restricted_profile_operations(tmp_path, monkeypatch):
    app, parent, controller, events = make_controller(tmp_path)
    try:
        controller.restore()
        monkeypatch.setattr(controller.settings, 'status', lambda: QSettings.Status.AccessError)
        controller.save_model_configuration()
        controller.sync_profiles()
        assert events == [('status', 'Could not save model configuration to settings'),
                          ('status', 'Could not save model profiles to settings')]
        controller.operation_available = lambda: False
        controller.update_profile_actions()
        assert not controller.controls.profile_selector.isEnabled()
        assert not controller.actions['profile_new'].isEnabled()
        assert controller.new_profile() is False
    finally:
        parent.close(); app.processEvents()
