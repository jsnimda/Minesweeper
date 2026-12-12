from PySide6.QtCore import QSettings

from tests.support.models import make_configuration_controller


def test_controller_restore_paths_and_signal_order(widget_parent, tmp_path):
    controller, events = make_configuration_controller(widget_parent, tmp_path)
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


def test_controller_write_errors_and_restricted_profile_operations(widget_parent, tmp_path, monkeypatch):
    controller, events = make_configuration_controller(widget_parent, tmp_path)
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
