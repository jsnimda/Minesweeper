from dataclasses import replace

import numpy as np
from PIL import Image
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from recognition_lab.app.preferences import DEFAULTS, PreferencesDialog
from recognition_lab.app.preferences_controller import PreferencesController
from recognition_lab.viewer.image_viewer import ImageViewer
from recognition_lab.viewer.sampling import SamplingConfig
from recognition_lab.viewer.viewport import ViewportTransform


def test_controls_and_retention():
    app = QApplication.instance() or QApplication([])
    dialog = PreferencesDialog(DEFAULTS)
    assert dialog.values() == DEFAULTS
    dialog.sampling_moderate_filter.setCurrentIndex(dialog.sampling_moderate_filter.findData('bilinear'))
    dialog.sampling_upsampling.setCurrentIndex(dialog.sampling_upsampling.findData('nearest'))
    assert all(not control.isEnabled() for control in dialog._adaptive_controls)
    dialog.sampling_upsampling.setCurrentIndex(dialog.sampling_upsampling.findData('adaptive'))
    assert all(control.isEnabled() for control in dialog._adaptive_controls)
    assert dialog.sampling_moderate_filter.currentData() == 'bilinear'
    dialog.restore_defaults()
    assert dialog.values() == DEFAULTS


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
