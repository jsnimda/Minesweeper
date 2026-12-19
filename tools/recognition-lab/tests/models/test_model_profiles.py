import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from recognition_lab.models.profiles import ModelProfiles
from recognition_lab.models.identity import ModelIdentity, fingerprint_before_load
from recognition_lab.models.configuration import load_configured
from recognition_lab.recognition.results import Detection, RecognitionResult
from tests.support.models import make_configuration_controller


@pytest.fixture
def window(isolate_window_project_root):
    from recognition_lab.app.main_window import MainWindow

    window = MainWindow()
    yield window
    window.close()
    QApplication.processEvents()


@pytest.fixture
def make_profile_controller(widget_parent, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()

    def restore():
        controller, _ = make_configuration_controller(widget_parent, project)
        controller.configuration_changed = controller.update_profile_actions
        controller.restore()
        controller.connect_signals()
        return controller

    return restore


def create(controller, monkeypatch, name):
    monkeypatch.setattr(controller, 'ask_profile_name', lambda *args: name)
    assert controller.new_profile()
    return controller.profiles.selected


def select(controller, ident):
    selector = controller.controls.profile_selector
    selector.setCurrentIndex(selector.findData(ident))


@pytest.mark.parametrize('stored', [None, 'unsupported', 'Sparse tiles (5-point)'])
def test_legacy_policy_is_ignored_and_application_setting_restored(make_profile_controller, monkeypatch, stored):
    controller = make_profile_controller()
    ident = create(controller, monkeypatch, 'Legacy')
    keys = ['models/inference_policy', f'model_profiles/items/{ident}/config/inference_policy']
    for key in keys:
        if stored is None:
            controller.settings.remove(key)
        else:
            controller.settings.setValue(key, stored)
    controller.settings.sync()
    restored = make_profile_controller()
    assert restored.profiles.selected == ident
    assert restored.controls.inference_policy.currentData() == 'full_tiles'
    assert 'inference_policy' not in restored.profiles.profiles[ident]['config']
    assert not restored.profile_is_modified()
    assert all(restored.settings.value(key) == stored for key in keys)
    restored.save_profile()
    assert restored.settings.value(keys[1]) is None
    assert restored.settings.value(keys[0]) == stored


def test_inference_settings_are_independent_of_profiles(make_profile_controller, monkeypatch):
    controller = make_profile_controller()
    first = create(controller, monkeypatch, 'First')
    controller.controls.yolo_path.setText('second.pt')
    second = create(controller, monkeypatch, 'Second')
    saved = dict(controller.profiles.profiles[second]['config'])
    controller.controls.device.setCurrentText('cpu')
    controller.controls.imgsz.setValue(640)
    controller.controls.conf.setValue(.4)
    controller.controls.padding.setValue(15)
    controller.controls.batch_size.setValue(4)
    policy = controller.controls.inference_policy
    policy.setCurrentIndex(policy.findData('sparse_tiles'))
    inference = {k: v for k, v in controller.model_configuration().items() if not k.endswith('/path')}
    assert not controller.profile_is_modified()
    assert controller.profiles.selected == second
    assert controller.profiles.profiles[second]['config'] == saved
    select(controller, first)
    assert {k: v for k, v in controller.model_configuration().items() if not k.endswith('/path')} == inference
    assert controller.controls.yolo_path.text() != 'second.pt'
    restored = make_profile_controller()
    assert restored.profiles.selected == first
    assert {k: v for k, v in restored.model_configuration().items() if not k.endswith('/path')} == inference


def test_profiles_round_trip_independent_snapshots_and_unicode(make_profile_controller, monkeypatch, tmp_path):
    controller = make_profile_controller()
    external = tmp_path / 'outside.pt'
    controller.controls.yolo_path.setText('detection.pt')
    controller.controls.phase_path.setText('geometry.pt')
    controller.controls.cell_path.setText(str(external))
    controller.controls.numeric_path.setText('nested/numeric.pt')
    controller.controls.device.setCurrentText('cpu')
    controller.controls.imgsz.setValue(640)
    controller.controls.conf.setValue(.4)
    controller.controls.padding.setValue(15)
    controller.controls.batch_size.setValue(4)
    original = controller.profile_configuration()
    one = create(controller, monkeypatch, '  測試 Model  ')
    assert controller.profiles.profiles[one]['name'] == '測試 Model'
    controller.controls.imgsz.setValue(320)
    two = create(controller, monkeypatch, 'Other')
    assert controller.profiles.profiles[one]['config'] == original
    assert controller.profiles.profiles[two]['config'] == original
    settings = QSettings(controller.settings.fileName(), QSettings.Format.IniFormat)
    restored = ModelProfiles(settings)
    assert restored.selected == two and restored.profiles[one]['config'] == original
    assert original['yolo/path'] == 'detection.pt'
    assert original['cell/path'] == str(external)
    assert original['numeric/path'] == 'nested/numeric.pt'
    for name in ('', '  ', '測試 model', 'OTHER'):
        with pytest.raises(ValueError): restored.create(name, original)


def test_modified_rename_save_and_restart(window, monkeypatch):
    from recognition_lab.app.main_window import MainWindow

    ident = create(window.configuration_controller, monkeypatch, 'First')
    original = window.configuration_controller.profile_configuration()
    window.model_controls.yolo_path.setText('changed.pt')
    assert window.configuration_controller.profile_is_modified() and window.actions['profile_save'].isEnabled()
    monkeypatch.setattr(window.configuration_controller, 'ask_profile_name', lambda *args: 'Renamed')
    window.configuration_controller.rename_profile()
    assert window.configuration_controller.profiles.selected == ident
    assert window.configuration_controller.profiles.profiles[ident]['config'] == original
    assert window.configuration_controller.profile_is_modified()
    settings_path = window.app_settings.fileName()
    window.workspace_controller.save_workspace()
    restored = MainWindow()
    try:
        assert restored.app_settings.fileName() == settings_path
        assert restored.configuration_controller.profiles.selected == ident
        assert restored.model_controls.yolo_path.text() == 'changed.pt' and restored.configuration_controller.profile_is_modified()
        assert all(getattr(restored.pipeline, key) is None for key in ('yolo', 'phase', 'cell', 'numeric'))
        restored.model_controls.yolo_path.setText(original['yolo/path'])
        assert not restored.configuration_controller.profile_is_modified()
        restored.model_controls.yolo_path.setText('updated.pt')
        restored.configuration_controller.save_profile()
        assert not restored.configuration_controller.profile_is_modified()
        assert restored.configuration_controller.profiles.profiles[ident]['config']['yolo/path'] == 'updated.pt'
    finally:
        restored.close(); QApplication.processEvents()


def test_switch_modified_profile_to_unnamed_preserves_work_and_saved_snapshot(window, monkeypatch):
    ident = create(window.configuration_controller, monkeypatch, 'Profile')
    saved = dict(window.configuration_controller.profiles.profiles[ident]['config'])
    window.model_controls.imgsz.setValue(640)
    working = window.configuration_controller.model_configuration()
    model = object()
    window.pipeline.yolo = model
    window.pipeline.yolo_path = window.configuration_controller.configured_path('yolo')
    window.pipeline.yolo_id = 42
    window.pipeline.yolo_identity = ModelIdentity('fingerprint', 'available')
    result = RecognitionResult([Detection('grid', .9, (0, 0, 10, 10))])
    window.session.selection.replace(result)
    window.lifecycle_controller.failures['yolo'] = 'Previous failure'
    monkeypatch.setattr(window.configuration_controller, 'confirm_profile_switch', lambda *args: pytest.fail('Unexpected confirmation'))

    select(window.configuration_controller, '')

    assert window.configuration_controller.profiles.selected == ''
    assert window.model_controls.profile_selector.currentData() == ''
    assert not window.configuration_controller.profile_is_modified() and not window.model_controls.profile_modified.text()
    assert window.configuration_controller.model_configuration() == working
    assert window.configuration_controller.profiles.profiles[ident]['config'] == saved
    assert window.pipeline.yolo is model and window.pipeline.yolo_id == 42
    assert window.session.result is result and window.lifecycle_controller.failures['yolo'] == 'Previous failure'
    settings = QSettings(window.app_settings.fileName(), QSettings.Format.IniFormat)
    assert settings.value('model_profiles/selected', type=str) == ''
    assert ModelProfiles(settings).profiles[ident]['config'] == saved


@pytest.mark.parametrize('choice', ['save', 'discard', 'cancel'])
def test_switch_named_save_discard_cancel(make_profile_controller, monkeypatch, choice):
    controller = make_profile_controller()
    first = create(controller, monkeypatch, 'First')
    controller.controls.yolo_path.setText('second.pt')
    second = create(controller, monkeypatch, 'Second')
    controller.controls.yolo_path.setText('edited.pt')
    before = controller.model_configuration()
    writes = []
    monkeypatch.setattr(controller, 'confirm_profile_switch', lambda unnamed: choice)
    original_save = controller.save_model_configuration
    monkeypatch.setattr(controller, 'save_model_configuration', lambda *a: (writes.append(True), original_save(*a)))
    select(controller, first)
    if choice == 'cancel':
        assert controller.profiles.selected == second and controller.model_configuration() == before
        assert controller.controls.profile_selector.currentData() == second and not writes
    else:
        assert controller.profiles.selected == first and controller.controls.yolo_path.text() != 'second.pt'
        assert len(writes) == 1
        assert controller.profiles.profiles[second]['config']['yolo/path'] == ('edited.pt' if choice == 'save' else 'second.pt')


@pytest.mark.parametrize('choice', ['save', 'discard', 'cancel'])
def test_switch_from_unnamed_protects_working_configuration(make_profile_controller, monkeypatch, choice):
    controller = make_profile_controller()
    target = create(controller, monkeypatch, 'Target')
    select(controller, '')
    controller.controls.yolo_path.setText('unnamed.pt')
    monkeypatch.setattr(controller, 'confirm_profile_switch', lambda unnamed: choice if unnamed else pytest.fail('expected unnamed'))
    monkeypatch.setattr(controller, 'ask_profile_name', lambda *args: 'Saved unnamed')
    select(controller, target)
    if choice == 'cancel':
        assert controller.profiles.selected == '' and controller.controls.yolo_path.text() == 'unnamed.pt'
    else:
        assert controller.profiles.selected == target and controller.controls.imgsz.value() == 1280
        saved = [entry for entry in controller.profiles.profiles.values() if entry['name'] == 'Saved unnamed']
        assert bool(saved) == (choice == 'save')
        if saved: assert saved[0]['config']['yolo/path'] == 'unnamed.pt'


def test_revert_delete_and_worker_restrictions(window, monkeypatch):
    ident = create(window.configuration_controller, monkeypatch, 'Profile')
    window.model_controls.yolo_path.setText('changed.pt')
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.No)
    window.configuration_controller.revert_profile(); window.configuration_controller.delete_profile()
    assert window.model_controls.yolo_path.text() == 'changed.pt' and ident in window.configuration_controller.profiles.profiles
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.Yes)
    window.configuration_controller.revert_profile()
    assert window.model_controls.yolo_path.text() != 'changed.pt' and not window.configuration_controller.profile_is_modified()
    window.model_controls.imgsz.setValue(700)
    from recognition_lab.app.operations import Worker
    monkeypatch.setattr(Worker, 'start', lambda self: None)
    window.operations.start_worker(lambda: None, lambda value: None)
    try:
        window.configuration_controller.update_profile_actions()
        assert not window.model_controls.profile_selector.isEnabled()
        assert not window.actions['profile_new'].isEnabled()
        window.configuration_controller.delete_profile()
        assert ident in window.configuration_controller.profiles.profiles
    finally:
        window.operations.worker.finished.emit()
    window.configuration_controller.update_profile_actions()
    window.configuration_controller.delete_profile()
    assert window.configuration_controller.profiles.selected == '' and ident not in window.configuration_controller.profiles.profiles
    assert window.model_controls.imgsz.value() == 700


def test_missing_selection_falls_back_without_losing_work(make_profile_controller):
    controller = make_profile_controller()
    controller.settings.setValue('model_profiles/selected', 'missing')
    controller.controls.imgsz.setValue(700)
    controller.settings.sync()
    restored = make_profile_controller()
    assert restored.profiles.selected == '' and restored.controls.imgsz.value() == 700


def test_switch_preserves_loaded_identity_and_reuses_checkpoint(window, monkeypatch, tmp_path):
    path = tmp_path / 'checkpoint.pt'; path.write_bytes(b'weights')
    window.model_controls.yolo_path.setText(str(path))
    first = create(window.configuration_controller, monkeypatch, 'First')
    window.model_controls.imgsz.setValue(640)
    second = create(window.configuration_controller, monkeypatch, 'Second')
    digest, _, status = fingerprint_before_load(path)
    model = object()
    window.pipeline.yolo = model
    window.pipeline.yolo_path = path
    window.pipeline.yolo_id = 42
    window.pipeline.yolo_identity = ModelIdentity(digest, status)
    result = RecognitionResult([Detection('grid', .9, (0, 0, 10, 10))])
    window.session.selection.replace(result)
    select(window.configuration_controller, first)
    assert window.pipeline.yolo is model and window.pipeline.yolo_id == 42 and window.session.result is result
    outcomes = load_configured(window.pipeline, [('yolo', window.configuration_controller.configured_path('yolo'), 'auto')], lambda *a: None)
    assert outcomes[0][1] == 'reused' and window.pipeline.yolo_id == 42
    select(window.configuration_controller, second)
    assert window.pipeline.yolo is model and window.pipeline.yolo_id == 42


def test_profile_path_change_clears_only_its_preparation_failure(window, monkeypatch):
    from recognition_lab.models.configuration import PreparationFailure
    from recognition_lab.models.preparation import preparation_key, preparation_request_key

    window.model_controls.device.setCurrentText('cpu')
    window.model_controls.yolo_path.setText('first.pt')
    first = create(window.configuration_controller, monkeypatch, 'First')
    window.model_controls.yolo_path.setText('second.pt')
    create(window.configuration_controller, monkeypatch, 'Second')
    for key in ('yolo', 'phase'):
        setattr(window.pipeline, key, object())
        setattr(window.pipeline, key + '_id', key)
        setattr(window.pipeline, key + '_path', window.configuration_controller.configured_path(key))
        settings = window.settings()
        window.pipeline.preparation.record_failure(key, PreparationFailure(
            preparation_request_key(window.pipeline, key, settings),
            preparation_key(window.pipeline, key, settings), f'{key} historical failure'))
    phase_failure = window.pipeline.preparation.failure('phase')
    window.log_event('warning', 'test', 'Historical preparation failure')
    before_log = window.session_log.text()
    select(window.configuration_controller, first)
    assert window.pipeline.preparation.failure('yolo') is None
    assert window.pipeline.preparation.failure('phase') == phase_failure
    assert before_log in window.session_log.text()
