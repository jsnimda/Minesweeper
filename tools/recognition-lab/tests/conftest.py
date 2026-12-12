import pytest


@pytest.fixture(autouse=True)
def isolate_window_project_root(monkeypatch, tmp_path):
    """Never let a test window read or write the user's local settings."""
    from recognition_lab.app import main_window as ui

    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path / 'project')


def lifecycle_for_test_window(window):
    """Build a lifecycle controller around a lightweight application test double."""
    from pathlib import Path
    from types import SimpleNamespace
    from recognition_lab.app.main_window import MainWindow
    from recognition_lab.models.lifecycle_controller import ModelLifecycleController
    from recognition_lab.recognition.pipeline import Settings

    controls = getattr(window, 'model_controls', SimpleNamespace())
    def start(action, done, **kwargs):
        window.start_worker(lambda: action(lambda *args: None), done, **kwargs)
    controller = ModelLifecycleController(
        controls, None, window.pipeline, Path.cwd(), {}, lambda: Settings(device='cpu'),
        lambda: False, lambda: window.worker is None, lambda: window.worker is None,
        start, lambda: window.next_job,
        lambda outcome: MainWindow.apply_model_change(window, outcome),
        lambda key: MainWindow._model_unloaded(window, key), lambda: None,
        window.log_event, lambda: None)
    controller.update_loaded = lambda: window.update_loaded()
    return controller
