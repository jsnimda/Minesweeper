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
