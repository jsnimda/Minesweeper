import os

import pytest


# Set these before test collection can import or construct Qt objects.
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['QT_SCALE_FACTOR'] = '1'


@pytest.fixture
def isolate_window_project_root(monkeypatch, tmp_path):
    """Never let a test window read or write the user's local settings."""
    from recognition_lab.app import main_window as ui

    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path / 'project')


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(scope='module')
def module_app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])
