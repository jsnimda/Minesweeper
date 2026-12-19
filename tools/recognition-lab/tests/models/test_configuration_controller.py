from PySide6.QtCore import QSettings

from tests.support.models import make_configuration_controller


def test_controller_restore_paths_and_signal_order(widget_parent, tmp_path):
    controller, events = make_configuration_controller(widget_parent, tmp_path)
    controller.settings.setValue('models/yolo/path', 'missing.pt')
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
    config.update({'phase/path': 'phase.pt', 'device': 'cpu', 'imgsz': 640})
    signals = []
    controller.controls.phase_path.textChanged.connect(lambda *_: signals.append(True))
    controller.apply_model_configuration(config)
    assert not signals
    assert events == [('path', 'phase'), ('refresh',)]
    assert controller.settings.value('models/phase/path') == 'phase.pt'
    assert controller.settings.value('models/imgsz', type=int) == controller.controls.imgsz.value()
    assert controller.controls.device.currentText() != 'cpu'
    assert controller.controls.imgsz.value() != 640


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


def test_equivalent_paths_restore_and_profile_comparison(widget_parent, tmp_path, monkeypatch):
    controller, events = make_configuration_controller(widget_parent, tmp_path)
    absolute = str(tmp_path / 'models' / 'custom.pt')
    controller.settings.setValue('models/yolo/path', absolute)
    controller.restore()
    controller.connect_signals()
    assert controller.controls.yolo_path.text() == 'custom.pt'
    config = controller.model_configuration()
    config['yolo/path'] = absolute
    ident = controller.profiles.create('Legacy', config)
    controller.profiles.select(ident)
    assert not controller.profile_is_modified()
    controller.apply_model_configuration(config)
    assert not [event for event in events if event[0] == 'path']
    controller.controls.yolo_path.setText(absolute)
    assert not [event for event in events if event[0] == 'path']
    monkeypatch.chdir(tmp_path.parent)
    assert controller.configured_path('yolo') == tmp_path / 'models' / 'custom.pt'
    controller.save_model_configuration()
    assert controller.settings.value('models/yolo/path') == 'custom.pt'
