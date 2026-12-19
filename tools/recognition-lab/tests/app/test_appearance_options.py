import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication

from recognition_lab.app.appearance import apply_appearance
from recognition_lab.app.preferences import DEFAULTS, PreferencesDialog


def test_options_and_defaults():
    app = QApplication.instance() or QApplication([])
    dialog = PreferencesDialog(DEFAULTS)
    for combo, expected in ((dialog.widget_style, [('System', 'system'), ('Fusion', 'fusion')]),
                            (dialog.color_scheme, [('System', 'system'), ('Light', 'light'), ('Dark', 'dark')])):
        assert [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())] == expected
        combo.setCurrentIndex(combo.count() - 1)
    dialog.restore_defaults()
    assert dialog.values()['widget_style'] == dialog.values()['color_scheme'] == 'system'


def test_scheme_and_palette_transitions(monkeypatch):
    app = QApplication.instance() or QApplication([])
    style = app.style().objectName()
    class Hints:
        requests = []
        def setColorScheme(self, scheme):
            self.requests.append(scheme)
        def unsetColorScheme(self):
            self.requests.append(None)
    hints = Hints()
    monkeypatch.setattr(app, 'styleHints', lambda: hints)
    try:
        for widget, scheme in [('fusion', 'dark'), ('system', 'system'), ('fusion', 'light'),
                               ('system', 'dark'), ('system', 'light'), ('fusion', 'system')]:
            apply_appearance(widget, scheme, style)
            assert app.style().objectName().lower() == (style.lower() if widget == 'system' else 'fusion')
            expected = {'light': Qt.ColorScheme.Light, 'dark': Qt.ColorScheme.Dark}.get(scheme) if widget == 'system' else None
            assert hints.requests[-1] == expected
            if widget == 'fusion' and scheme != 'system':
                assert app.palette().color(QPalette.ColorRole.Window).name() == {'light': '#efefef', 'dark': '#353535'}[scheme]
            else:
                assert app.palette() == app.style().standardPalette()
    finally:
        apply_appearance('system', 'system', style)


def test_repeated_fusion_dark_does_not_reset_palette():
    app = QApplication.instance() or QApplication([])
    style = app.style().objectName()
    changes = []
    app.paletteChanged.connect(changes.append)
    try:
        apply_appearance('fusion', 'dark', style)
        app.processEvents()
        changes.clear()
        apply_appearance('fusion', 'dark', style)
        app.processEvents()
        assert not changes
        assert app.palette().color(QPalette.ColorRole.Window).name() == '#353535'
        assert app.palette().color(QPalette.ColorRole.Button).name() == '#454545'
        assert app.palette().color(QPalette.ColorRole.Text).name() == '#f0f0f0'
    finally:
        app.paletteChanged.disconnect(changes.append)
        apply_appearance('system', 'system', style)
