import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from recognition_lab.app import main_window as ui
from recognition_lab.models.profiles import ModelProfiles
from recognition_lab.models.identity import ModelIdentity, fingerprint_before_load
from recognition_lab.models.configuration import load_configured
from recognition_lab.recognition.results import Detection, RecognitionResult


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


@pytest.fixture
def window(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path / 'project')
    window = ui.MainWindow()
    yield window
    window.close(); app.processEvents()


def create(window, monkeypatch, name):
    monkeypatch.setattr(window.configuration_controller, 'ask_profile_name', lambda *args: name)
    assert window.configuration_controller.new_profile()
    return window.configuration_controller.profiles.selected


def select(window, ident):
    window.model_controls.profile_selector.setCurrentIndex(window.model_controls.profile_selector.findData(ident))


def test_profiles_round_trip_independent_snapshots_and_unicode(window, monkeypatch, tmp_path):
    external = tmp_path / 'outside.pt'
    window.model_controls.yolo_path.setText('models/detection.pt')
    window.model_controls.phase_path.setText('models/geometry.pt')
    window.model_controls.cell_path.setText(str(external))
    window.model_controls.numeric_path.setText('models/numeric.pt')
    window.model_controls.device.setCurrentText('cpu'); window.model_controls.imgsz.setValue(640)
    window.model_controls.conf.setValue(.4); window.model_controls.padding.setValue(15); window.model_controls.batch_size.setValue(4)
    original = window.configuration_controller.model_configuration()
    one = create(window, monkeypatch, '  測試 Model  ')
    assert window.configuration_controller.profiles.profiles[one]['name'] == '測試 Model'
    window.model_controls.imgsz.setValue(320)
    two = create(window, monkeypatch, 'Other')
    assert window.configuration_controller.profiles.profiles[one]['config'] == original
    assert window.configuration_controller.profiles.profiles[two]['config']['imgsz'] == 320
    settings = QSettings(window.app_settings.fileName(), QSettings.Format.IniFormat)
    restored = ModelProfiles(settings)
    assert restored.selected == two and restored.profiles[one]['config'] == original
    assert original['yolo/path'] == 'models/detection.pt'
    assert original['cell/path'] == str(external)
    for name in ('', '  ', '測試 model', 'OTHER'):
        with pytest.raises(ValueError): restored.create(name, original)


def test_modified_rename_save_and_restart(window, monkeypatch):
    ident = create(window, monkeypatch, 'First')
    original = window.configuration_controller.model_configuration()
    window.model_controls.imgsz.setValue(640)
    assert window.configuration_controller.profile_is_modified() and window.actions['profile_save'].isEnabled()
    monkeypatch.setattr(window.configuration_controller, 'ask_profile_name', lambda *args: 'Renamed')
    window.configuration_controller.rename_profile()
    assert window.configuration_controller.profiles.selected == ident
    assert window.configuration_controller.profiles.profiles[ident]['config'] == original
    assert window.configuration_controller.profile_is_modified()
    settings_path = window.app_settings.fileName()
    window.workspace_controller.save_workspace()
    restored = ui.MainWindow()
    try:
        assert restored.app_settings.fileName() == settings_path
        assert restored.configuration_controller.profiles.selected == ident
        assert restored.model_controls.imgsz.value() == 640 and restored.configuration_controller.profile_is_modified()
        assert all(getattr(restored.pipeline, key) is None for key in ('yolo', 'phase', 'cell', 'numeric'))
        restored.model_controls.imgsz.setValue(original['imgsz'])
        assert not restored.configuration_controller.profile_is_modified()
        restored.model_controls.imgsz.setValue(512)
        restored.configuration_controller.save_profile()
        assert not restored.configuration_controller.profile_is_modified()
        assert restored.configuration_controller.profiles.profiles[ident]['config']['imgsz'] == 512
    finally:
        restored.close(); QApplication.processEvents()


def test_switch_modified_profile_to_unnamed_preserves_work_and_saved_snapshot(window, monkeypatch):
    ident = create(window, monkeypatch, 'Profile')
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

    select(window, '')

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
def test_switch_named_save_discard_cancel(window, monkeypatch, choice):
    first = create(window, monkeypatch, 'First')
    window.model_controls.imgsz.setValue(640)
    second = create(window, monkeypatch, 'Second')
    window.model_controls.imgsz.setValue(512)
    before = window.configuration_controller.model_configuration()
    writes = []
    monkeypatch.setattr(window.configuration_controller, 'confirm_profile_switch', lambda unnamed: choice)
    original_save = window.configuration_controller.save_model_configuration
    monkeypatch.setattr(window.configuration_controller, 'save_model_configuration', lambda *a: (writes.append(True), original_save(*a)))
    select(window, first)
    if choice == 'cancel':
        assert window.configuration_controller.profiles.selected == second and window.configuration_controller.model_configuration() == before
        assert window.model_controls.profile_selector.currentData() == second and not writes
    else:
        assert window.configuration_controller.profiles.selected == first and window.model_controls.imgsz.value() == 1280
        assert len(writes) == 1
        assert window.configuration_controller.profiles.profiles[second]['config']['imgsz'] == (512 if choice == 'save' else 640)


@pytest.mark.parametrize('choice', ['save', 'discard', 'cancel'])
def test_switch_from_unnamed_protects_working_configuration(window, monkeypatch, choice):
    target = create(window, monkeypatch, 'Target')
    select(window, '')
    window.model_controls.imgsz.setValue(700)
    monkeypatch.setattr(window.configuration_controller, 'confirm_profile_switch', lambda unnamed: choice if unnamed else pytest.fail('expected unnamed'))
    monkeypatch.setattr(window.configuration_controller, 'ask_profile_name', lambda *args: 'Saved unnamed')
    select(window, target)
    if choice == 'cancel':
        assert window.configuration_controller.profiles.selected == '' and window.model_controls.imgsz.value() == 700
    else:
        assert window.configuration_controller.profiles.selected == target and window.model_controls.imgsz.value() == 1280
        saved = [entry for entry in window.configuration_controller.profiles.profiles.values() if entry['name'] == 'Saved unnamed']
        assert bool(saved) == (choice == 'save')
        if saved: assert saved[0]['config']['imgsz'] == 700


def test_revert_delete_and_worker_restrictions(window, monkeypatch):
    ident = create(window, monkeypatch, 'Profile')
    window.model_controls.imgsz.setValue(640)
    monkeypatch.setattr(ui.QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.No)
    window.configuration_controller.revert_profile(); window.configuration_controller.delete_profile()
    assert window.model_controls.imgsz.value() == 640 and ident in window.configuration_controller.profiles.profiles
    monkeypatch.setattr(ui.QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.Yes)
    window.configuration_controller.revert_profile()
    assert window.model_controls.imgsz.value() == 1280 and not window.configuration_controller.profile_is_modified()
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


def test_missing_selection_falls_back_without_losing_work(window):
    window.app_settings.setValue('model_profiles/selected', 'missing')
    window.model_controls.imgsz.setValue(700)
    window.app_settings.sync()
    restored = ui.MainWindow()
    try:
        assert restored.configuration_controller.profiles.selected == '' and restored.model_controls.imgsz.value() == 700
    finally:
        restored.close(); QApplication.processEvents()


def test_switch_preserves_loaded_identity_and_reuses_checkpoint(window, monkeypatch, tmp_path):
    path = tmp_path / 'checkpoint.pt'; path.write_bytes(b'weights')
    window.model_controls.yolo_path.setText(str(path))
    first = create(window, monkeypatch, 'First')
    window.model_controls.imgsz.setValue(640)
    second = create(window, monkeypatch, 'Second')
    digest, _, status = fingerprint_before_load(path)
    model = object()
    window.pipeline.yolo = model
    window.pipeline.yolo_path = path
    window.pipeline.yolo_id = 42
    window.pipeline.yolo_identity = ModelIdentity(digest, status)
    result = RecognitionResult([Detection('grid', .9, (0, 0, 10, 10))])
    window.session.selection.replace(result)
    select(window, first)
    assert window.pipeline.yolo is model and window.pipeline.yolo_id == 42 and window.session.result is result
    outcomes = load_configured(window.pipeline, [('yolo', window.configuration_controller.configured_path('yolo'), 'auto')], lambda *a: None)
    assert outcomes[0][1] == 'reused' and window.pipeline.yolo_id == 42
    select(window, second)
    assert window.pipeline.yolo is model and window.pipeline.yolo_id == 42


def test_profile_path_change_clears_only_its_preparation_failure(window, monkeypatch):
    from recognition_lab.models.configuration import PreparationFailure
    from recognition_lab.models.preparation import preparation_key, preparation_request_key

    window.model_controls.device.setCurrentText('cpu')
    window.model_controls.yolo_path.setText('models/first.pt')
    first = create(window, monkeypatch, 'First')
    window.model_controls.yolo_path.setText('models/second.pt')
    create(window, monkeypatch, 'Second')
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
    select(window, first)
    assert window.pipeline.preparation.failure('yolo') is None
    assert window.pipeline.preparation.failure('phase') == phase_failure
    assert before_log in window.session_log.text()
