import pytest


@pytest.fixture(autouse=True)
def isolate_window_project_root(monkeypatch, tmp_path):
    """Never let a test window read or write the user's local settings."""
    from recognition_lab.app import main_window as ui

    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path / 'project')
