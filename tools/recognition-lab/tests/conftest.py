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
    from recognition_lab.models.lifecycle_controller import ModelLifecycleController
    from recognition_lab.recognition.pipeline import Settings

    controls = getattr(window, 'model_controls', SimpleNamespace())
    controller = ModelLifecycleController(
        controls, None, window.pipeline, Path.cwd(), {}, lambda: Settings(device='cpu'),
        lambda: False, window.operations, lambda: False,
        window.recognition_controller.model_changed, window.recognition_controller.invalidate_model_results,
        window.recognition_controller.models_unloaded,
        window.log_event, lambda: None)
    controller.update_loaded = lambda: window.update_loaded()
    return controller


def recognition_session(image, result=None):
    from recognition_lab.capture.screen import Frame
    from recognition_lab.recognition.session import RecognitionSession

    session = RecognitionSession()
    session.replace_frame(Frame(image, None, 'test'))
    if result is not None:
        session.selection.replace(result)
    return session


def recognition_controller(session, pipeline, operations=None, **overrides):
    """Exercise the real controller with injectable worker delivery and presentation spies."""
    from recognition_lab.app.operations import OperationController
    from recognition_lab.recognition.controller import RecognitionController
    from recognition_lab.recognition.pipeline import Settings

    def ignore(*args, **kwargs):
        pass

    def unexpected_warning(title, message):
        pytest.fail(f'{title}: {message}')

    callbacks = dict(settings=lambda: Settings(device='cpu'), capture_in_progress=lambda: False,
                     log_event=ignore, warn=unexpected_warning, derived_changed=ignore,
                     show_prediction=ignore, before_replace=ignore, snapshot_changed=ignore, status_changed=ignore)
    callbacks.update(overrides)
    if operations is None:
        operations = OperationController(lambda: session.generation, callbacks['log_event'])
    return RecognitionController(session, pipeline, operations, **callbacks)
