from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QFormLayout, QGroupBox, QToolButton, QWidget

from recognition_lab.models.controls import ModelControls


def test_model_controls_form_and_actions(tmp_path):
    app = QApplication.instance() or QApplication([])
    container = QWidget(); form = QFormLayout(container)
    keys = ('yolo', 'phase', 'cell', 'numeric')
    profile = ('profile_save', 'profile_new', 'profile_rename', 'profile_revert', 'profile_delete')
    action_keys = (*profile, *(f'{verb}_{key}' for key in keys for verb in ('load', 'unload')),
                   'load_all_models', 'unload_all_models')
    actions = {key: QAction(key, container) for key in action_keys}
    browsed = []
    controls = ModelControls(form, actions, tmp_path, browsed.append)
    try:
        assert [controls.checkpoint_field(key).text() for key in keys] == [name for name in
                ('detection.pt', 'geometry.pt', 'cell_recognition.pt', 'numeric_recognition.pt')]
        for key, name in zip(keys, ('detection.pt', 'geometry.pt', 'cell_recognition.pt', 'numeric_recognition.pt')):
            tooltip = controls.checkpoint_field(key).toolTip()
            assert name in tooltip and 'models directory' in tooltip
        assert controls.device.currentText() == 'auto'
        assert (controls.imgsz.value(), controls.conf.value(), controls.padding.value(), controls.batch_size.value()) == (1280, .25, 0, 8)
        assert (controls.imgsz.minimum(), controls.imgsz.maximum()) == (32, 8192)
        assert controls.profile_menu_button.menu().actions() == [actions[key] for key in profile]
        for key, button in zip(keys, controls.model_browse_buttons):
            button.click()
            assert browsed[-1] is controls.checkpoint_field(key)
        buttons = container.findChildren(QToolButton)
        for key in keys:
            for verb in ('load', 'unload'):
                button = next(button for button in buttons if button.defaultAction() is actions[f'{verb}_{key}'])
                assert button.text() == verb.title()
                assert button.accessibleName() == actions[f'{verb}_{key}'].text()
        container.resize(900, 1000); container.show(); app.processEvents()
        fields = [controls.checkpoint_field(key) for key in keys]
        assert len({(field.x(), field.width()) for field in fields}) == 1
        width = fields[0].width()
        container.resize(1100, 1000); app.processEvents()
        assert len({(field.x(), field.width()) for field in fields}) == 1
        assert fields[0].width() > width
        for key in keys:
            button = next(button for button in buttons if button.defaultAction() is actions[f'load_{key}'])
            actions[f'load_{key}'].setEnabled(False)
            assert button.text() == 'Load' and button.accessibleName() == actions[f'load_{key}'].text()
        for key in ('load_all_models', 'unload_all_models'):
            assert any(button.defaultAction() is actions[key] for button in buttons)
        groups = {group.title(): group for group in container.findChildren(QGroupBox)}
        assert set(groups) == {'Models', 'Inference settings'}
        models = groups['Models']
        inference = groups['Inference settings']
        assert not models.isCheckable() and not inference.isCheckable()
        for widget in (controls.profile_selector, controls.profile_menu_button, controls.profile_modified,
                       controls.loaded, *fields, *controls.model_browse_buttons):
            assert models.isAncestorOf(widget)
        for key in (*keys,):
            for verb in ('load', 'unload'):
                button = next(button for button in buttons if button.defaultAction() is actions[f'{verb}_{key}'])
                assert models.isAncestorOf(button)
        for widget in (controls.device, controls.imgsz, controls.conf, controls.padding,
                       controls.batch_size, controls.inference_policy, controls.film_surface_context):
            assert inference.isAncestorOf(widget) and not models.isAncestorOf(widget)
        labels = [models.layout().itemAt(i, QFormLayout.ItemRole.LabelRole).widget().text()
                  for i in range(models.layout().rowCount())]
        assert labels == ['Profile', 'YOLO', 'PhaseGridUNet', 'Cell', 'Numeric', 'Status',
                          'load_all_models', 'unload_all_models']
        assert not models.isAncestorOf(controls.settings_status)
        assert not models.isAncestorOf(controls.cell_status)
        selector = controls.inference_policy
        assert selector.currentData() == 'full_tiles'
        assert [(selector.itemText(i), selector.itemData(i)) for i in range(selector.count())] == [
            ('Full tiles', 'full_tiles'), ('Sparse tiles (5-point)', 'sparse_tiles')]
        assert 'directional retries' in selector.toolTip()
        assert controls.loaded.text() == 'No models loaded'
        assert controls.cell_status.text() == 'No cell recognition result.'
        controls.loaded.setText('Loaded'); controls.settings_status.setText('Pending'); controls.cell_status.setText('Cells')
        assert (controls.loaded.text(), controls.settings_status.text(), controls.cell_status.text()) == ('Loaded', 'Pending', 'Cells')
        controls.set_enabled(False)
        assert not selector.isEnabled()
        assert all(not controls.checkpoint_field(key).isEnabled() for key in keys)
        assert not controls.device.isEnabled() and all(not button.isEnabled() for button in controls.model_browse_buttons)
        controls.set_enabled(True)
        assert all(controls.checkpoint_field(key).isEnabled() for key in keys)
    finally:
        container.close()
        app.processEvents()
