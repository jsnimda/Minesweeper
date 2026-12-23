import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tests.support.callback_exceptions import pytest_sessionstart
from tests.support.qt import delete_widget


# Set these before test collection can import or construct Qt objects.
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['QT_SCALE_FACTOR'] = '1'


@pytest.fixture
def widget_parent(app):
    """Provide a temporary widget that also owns any child controls and dialogs."""
    from PySide6.QtWidgets import QWidget

    parent = QWidget()
    yield parent
    delete_widget(parent)


@pytest.fixture
def isolate_window_project_root(app, monkeypatch, tmp_path):
    """Isolate settings, desktop access and the lifetime of each test's windows."""
    import mss
    from recognition_lab.app import main_window as ui

    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path / 'project')

    # MSS lists the virtual desktop first, then the individual monitors.
    def desktop():
        monitor = dict(left=0, top=0, width=1280, height=800)
        return nullcontext(SimpleNamespace(monitors=[monitor.copy(), monitor]))

    monkeypatch.setattr(mss, 'MSS', desktop)
    existing = set(app.topLevelWidgets())
    yield

    # close() hides a window. Its widgets still receive application-wide style
    # changes until Qt destroys them. The overlay has no QObject parent.
    for window in app.topLevelWidgets():
        if isinstance(window, ui.MainWindow) and window not in existing:
            delete_widget(window.overlay)
            delete_widget(window)


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(scope='module')
def module_app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])
