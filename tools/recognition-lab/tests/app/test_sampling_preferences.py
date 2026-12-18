from dataclasses import replace

import numpy as np
from PIL import Image
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QScrollArea

from recognition_lab.app.preferences import CATEGORIES, DEFAULTS, PreferencesDialog
from recognition_lab.app.preferences_controller import PreferencesController
from recognition_lab.viewer.image_viewer import ImageViewer
from recognition_lab.viewer.sampling import SamplingConfig
from recognition_lab.viewer.viewport import ViewportTransform


def test_controls_and_retention():
    app = QApplication.instance() or QApplication([])
    dialog = PreferencesDialog(DEFAULTS)
    assert dialog.values() == DEFAULTS
    dialog.categories.setCurrentRow(CATEGORIES.index('Image Viewer'))
    dialog.show()
    app.processEvents()
    group = dialog.adaptive_group
    controls = (dialog.sampling_moderate_filter, dialog.sampling_high_filter,
                dialog.sampling_transition_percent, dialog.sampling_prefer_integer_nearest)
    assert group.title() == 'Adaptive upsampling' and not group.isCheckable()
    assert group.isVisible() and group.isEnabled()
    assert all(control.parentWidget() is group for control in controls)
    dialog.sampling_moderate_filter.setCurrentIndex(dialog.sampling_moderate_filter.findData('nearest'))
    dialog.sampling_high_filter.setCurrentIndex(dialog.sampling_high_filter.findData('bilinear'))
    dialog.sampling_transition_percent.setValue(550.25)
    dialog.sampling_prefer_integer_nearest.setChecked(True)
    for mode in ('nearest', 'bilinear'):
        dialog.sampling_upsampling.setCurrentIndex(dialog.sampling_upsampling.findData(mode))
        assert group.isVisible() and not group.isEnabled()
        assert all(not control.isEnabled() for control in controls)
        assert (dialog.sampling_moderate_filter.currentData(), dialog.sampling_high_filter.currentData(),
                dialog.sampling_transition_percent.value(), dialog.sampling_prefer_integer_nearest.isChecked()) == (
                    'nearest', 'bilinear', 550.25, True)
    dialog.sampling_upsampling.setCurrentIndex(dialog.sampling_upsampling.findData('adaptive'))
    assert group.isEnabled() and all(control.isEnabled() for control in controls)
    dialog.sampling_upsampling.setCurrentIndex(dialog.sampling_upsampling.findData('nearest'))
    dialog.restore_defaults()
    assert dialog.values() == DEFAULTS
    assert group.isEnabled() and all(control.isEnabled() for control in controls)
    dialog.close()


def test_category_navigation_layout_and_unsaved_edits(app):
    dialog = PreferencesDialog(DEFAULTS)
    try:
        dialog.resize(500, 250)
        dialog.show()
        app.processEvents()
        assert [dialog.categories.item(i).text() for i in range(dialog.categories.count())] == list(CATEGORIES)
        for index, category in enumerate(CATEGORIES):
            dialog.categories.setCurrentRow(index)
            assert dialog.pages.currentIndex() == index
            scroll = dialog.pages.currentWidget()
            assert isinstance(scroll, QScrollArea) and scroll.widgetResizable()
            assert scroll.widget().layout().itemAt(0).widget().text() == category
            assert scroll.widget().layout().itemAt(scroll.widget().layout().count() - 1).spacerItem()

        dialog.categories.setCurrentRow(CATEGORIES.index('Appearance'))
        dialog.toolbar.setCurrentIndex(dialog.toolbar.findData('icons'))
        dialog.categories.setCurrentRow(CATEGORIES.index('Image Viewer'))
        dialog.sampling_transition_percent.setValue(550)
        app.processEvents()
        scroll = dialog.pages.currentWidget()
        sidebar_geometry = dialog.categories.geometry()
        assert scroll.verticalScrollBar().maximum() > 0
        scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
        app.processEvents()
        assert dialog.categories.geometry() == sidebar_geometry
        assert scroll.verticalScrollBar().value() > 0
        dialog.categories.setCurrentRow(CATEGORIES.index('General'))
        dialog.tooltips.setChecked(False)
        dialog.categories.setCurrentRow(CATEGORIES.index('Appearance'))
        assert dialog.toolbar.currentData() == 'icons'
        assert dialog.values()['sampling_transition_percent'] == 550
        assert not dialog.values()['tooltips']
        old_height = dialog.categories.height()
        dialog.resize(500, 500)
        app.processEvents()
        assert dialog.categories.height() > old_height
    finally:
        dialog.close()
        app.processEvents()


def test_persist_reload_and_apply(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    class Parent:
        canvas = ImageViewer()
    parent = Parent()
    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    controller = PreferencesController(settings, parent, 'Fusion', lambda _: None, lambda: None)
    parent.canvas.set_image(Image.fromarray(np.zeros((8, 8, 4), dtype=np.uint8)))
    parent.canvas.set_transform(ViewportTransform(2.5, 3, 4))
    resource, transform = parent.canvas.sampling_image, parent.canvas.transform
    def accept(dialog):
        dialog.sampling_downsampling.setCurrentIndex(dialog.sampling_downsampling.findData('bilinear'))
        dialog.sampling_upsampling.setCurrentIndex(dialog.sampling_upsampling.findData('nearest'))
        dialog.sampling_transition_percent.setValue(550.25)
        dialog.accept()
        return dialog.result()
    monkeypatch.setattr(PreferencesDialog, 'exec', accept)
    # Dialog expects a QWidget parent.
    controller.dialog_parent = None
    monkeypatch.setattr('recognition_lab.app.preferences_controller.PreferencesDialog',
                        lambda values, parent: PreferencesDialog(values))
    controller.dialog_parent = parent
    controller.edit_preferences()
    assert parent.canvas.sampling_config == replace(SamplingConfig(), downsampling='bilinear', upsampling='nearest', transition_percent=550.25)
    assert parent.canvas.sampling_image is resource and parent.canvas.transform == transform
    reloaded = PreferencesController(settings, None, 'Fusion', lambda _: None, lambda: None)
    assert reloaded.values == controller.values
    parent.canvas.set_image(Image.new('RGBA', (2, 2)))
    assert parent.canvas.sampling_image is not resource
    assert parent.canvas.sampling_config == controller.sampling_config()
    parent.canvas.set_image(None)
    assert parent.canvas.sampling_image is None


def test_viewer_paint_selects_configured_modes(monkeypatch):
    from PySide6.QtGui import QPixmap
    from recognition_lab.viewer.sampling_image import SamplingImage

    app = QApplication.instance() or QApplication([])
    viewer = ImageViewer()
    viewer.resize(200, 200)
    viewer.set_image(Image.new('RGBA', (16, 16), 'white'))
    seen = []
    draw = SamplingImage.draw
    def record(self, canvas, mode):
        seen.append(mode)
        draw(self, canvas, mode)
    monkeypatch.setattr(SamplingImage, 'draw', record)
    viewer.set_sampling_config(SamplingConfig(upsampling='bilinear'))
    resource = viewer.sampling_image
    for scale, expected in [(.5, 'mipmap'), (1, 'nearest'), (1.5, 'bilinear')]:
        viewer.set_transform(ViewportTransform(scale, .2, .3))
        viewer.render(QPixmap(200, 200))
        assert seen[-1] == expected
        assert viewer.sampling_image is resource
    viewer.set_sampling_config(SamplingConfig(downsampling='bilinear', upsampling='bilinear'))
    viewer.render(QPixmap(200, 200))
    assert seen[-1] == 'bilinear'
    assert viewer.sampling_image is resource


def test_removed_filter_preferences_migrate_on_load(tmp_path):
    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    for name in ('upsampling', 'moderate_filter', 'high_filter'):
        settings.setValue('preferences/sampling_' + name, 'antialiased_nearest')
    settings.setValue('preferences/sampling_transition_percent', 550.25)
    settings.setValue('preferences/sampling_prefer_integer_nearest', True)
    controller = PreferencesController(settings, None, 'Fusion', lambda _: None, lambda: None)
    config = controller.sampling_config()
    assert (config.upsampling, config.moderate_filter, config.high_filter) == ('bilinear',) * 3
    assert config.transition_percent == 550.25 and config.prefer_integer_nearest
