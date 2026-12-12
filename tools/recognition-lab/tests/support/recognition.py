import pytest


def recognition_session(image, result=None):
    from recognition_lab.capture.frame import Frame
    from recognition_lab.recognition.session import RecognitionSession

    session = RecognitionSession()
    session.replace_frame(Frame(image, None, 'test'))
    if result is not None:
        session.selection.replace(result)
    return session


def recognition_controller(session, pipeline, operations=None, **overrides):
    """Exercise the real controller with injectable worker delivery and presentation spies."""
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
        from recognition_lab.app.operations import OperationController
        operations = OperationController(lambda: session.generation, callbacks['log_event'])
    return RecognitionController(session, pipeline, operations, **callbacks)
