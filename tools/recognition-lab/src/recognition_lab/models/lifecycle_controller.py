from .configuration import MODEL_KEYS, load_configured, summary


class ModelLifecycleController:
    def __init__(self, controls, configuration, pipeline, project_root, actions, settings,
                 warm_up, operations, capture_in_progress,
                 model_changed, model_unloaded, bulk_unloaded, log_event, update_action_states):
        self.model_controls = controls
        self.configuration_controller = configuration
        self.pipeline = pipeline
        self.project_root = project_root
        self.actions = actions
        self.settings = settings
        self.warm_up = warm_up
        self.operations = operations
        self.capture_in_progress = capture_in_progress
        self.model_changed = model_changed
        self.model_unloaded = model_unloaded
        self.bulk_unloaded = bulk_unloaded
        self.log_event = log_event
        self.update_action_states = update_action_states
        self.failures = {}
        self.preparation_summary = None

    def checkpoint_changed(self, key):
        self.failures.pop(key, None)
        self.pipeline.preparation.clear_failure(key)

    def device_changed(self, *args):
        for key in ('cell', 'numeric'):
            self.failures.pop(key, None)

    def record_failure(self, key, error):
        self.failures[key] = error
        self.update_loaded()

    def consume_preparation_summary(self):
        result = self.preparation_summary
        self.preparation_summary = None
        return result

    def update_action_availability(self, idle):
        for key in MODEL_KEYS:
            self.actions['load_' + key].setEnabled(idle and self.configuration_controller.configured_path(key) is not None)
            self.actions['unload_' + key].setEnabled(idle and getattr(self.pipeline, key) is not None)
        self.actions['load_all_models'].setEnabled(idle and any(self.configuration_controller.configured_path(key) is not None for key in MODEL_KEYS))
        self.actions['unload_all_models'].setEnabled(idle and any(getattr(self.pipeline, key) is not None for key in MODEL_KEYS))

    def model_action(self, key, load):
        if self.operations.active: return
        if not load:
            getattr(self.pipeline, 'unload_'+key)()
            self.failures.pop(key, None)
            self.model_unloaded(key)
            self.log_event('info', f'{key} model', 'Unloaded'); self.update_loaded(); return
        path = self.configuration_controller.configured_path(key)
        if path is None: return
        device = self.model_controls.device.currentText()
        settings = self.settings()
        warm_up = self.warm_up()
        outcomes = []
        def action(progress):
            outcomes.extend(load_configured(self.pipeline, [(key, path, device)], progress,
                                            settings=settings, warm_up=warm_up, force=True, raise_load=True))
        verb = 'replacement' if getattr(self.pipeline, key) is not None else 'load'
        def loaded(_):
            outcome = outcomes[0]
            self.failures.pop(key, None)
            if outcome.changed: self.model_changed(outcome)
            self.update_loaded()
            identity = getattr(self.pipeline, key + '_identity')
            self.log_event('info', f'{key} model {verb}', f'Checkpoint {path}; SHA-256 {identity.sha256 or identity.fingerprint_status if identity else "unavailable"}', self.operations.current_job)
            self.preparation_summary = summary(outcomes)
            self.log_event('warning' if outcome.preparation == 'failed' else 'info',
                           f'{key} model {verb}', f'{key}: {outcome.load}; {outcome.detail}', self.operations.current_job)
        self.operations.start_with_progress(action, loaded, guard_generation=False, operation=f'{key} model {verb}')

    def load_all_models(self):
        if self.operations.active or self.capture_in_progress(): return
        device = self.model_controls.device.currentText()
        configurations = [(key, self.configuration_controller.configured_path(key), device) for key in MODEL_KEYS]
        if not any(path is not None for _, path, _ in configurations): return
        settings = self.settings()
        warm_up = self.warm_up()
        def action(progress):
            return load_configured(self.pipeline, configurations, progress, settings=settings, warm_up=warm_up)
        def completed(outcomes):
            for outcome in outcomes:
                key = outcome.key
                if outcome.load == 'failed':
                    self.failures[key] = outcome.error
                else:
                    self.failures.pop(key, None)
                if outcome.changed: self.model_changed(outcome)
                self.log_event('error' if outcome.load == 'failed' or outcome.preparation == 'failed' else 'info',
                               'load all models', f'{key}: {outcome.load}' + (f' — {outcome.detail}' if outcome.detail else ''), self.operations.current_job)
            unconfigured = sum(path is None for _, path, _ in configurations)
            self.preparation_summary = summary(outcomes, unconfigured)
            self.log_event('info', 'load all models', self.preparation_summary, self.operations.current_job)
            self.update_loaded()
        self.operations.start_with_progress(action, completed, guard_generation=False, operation='load all models')

    def unload_all_models(self):
        if self.operations.active or self.capture_in_progress(): return
        had_models = any(getattr(self.pipeline, key) is not None for key in MODEL_KEYS)
        for key in MODEL_KEYS:
            if getattr(self.pipeline, key) is not None:
                self.model_action(key, False)
        if had_models:
            self.bulk_unloaded()

    def preparation_failure(self, key):
        from .preparation import preparation_key, preparation_request_key
        settings = self.settings()
        try:
            signature = preparation_key(self.pipeline, key, settings)
        except Exception:
            signature = None
        failure = self.pipeline.preparation.failure(key)
        request = preparation_request_key(self.pipeline, key, settings)
        if failure and (failure.request != request or
                        failure.signature is not None and failure.signature != signature):
            self.pipeline.preparation.clear_failure(key)
            failure = None
        return failure

    def model_preparation_status(self, key):
        from .preparation import preparation_key, still_on_device
        failure = self.preparation_failure(key)
        if failure: return 'Failed — ' + failure.error
        prepared = self.pipeline.preparation.signature(key)
        settings = self.settings()
        try:
            signature = preparation_key(self.pipeline, key, settings)
        except Exception:
            signature = None
        if prepared is None: return 'Loaded, not prepared'
        if signature != prepared: return 'Outdated'
        try:
            if not still_on_device(self.pipeline, key, settings): return 'Outdated'
        except Exception:
            return 'Outdated'
        return 'Prepared for representative inputs'

    def update_loaded(self):
        def describe(label, key):
            path = getattr(self.pipeline, key + '_path')
            identity = getattr(self.pipeline, key + '_identity')
            configured = self.configuration_controller.configured_path(key)
            failure = self.failures.get(key)
            changed = path is not None and (configured != path or
                (key in ('cell', 'numeric') and getattr(self.pipeline, key + '_requested_device', None) != self.model_controls.device.currentText()))
            status = ('No checkpoint configured' if configured is None else 'Loading failed: ' + failure if failure else
                      'Configured, not loaded' if path is None else 'Configuration changed since loading' if changed else 'Configured checkpoint loaded')
            if path is None:
                if self.pipeline.preparation.failure(key) is not None:
                    preparation = self.model_preparation_status(key)
                    if preparation.startswith('Failed'): status += f'\nPreparation: {preparation}; model unavailable'
                return f'{label}: {status}'
            preparation = self.model_preparation_status(key)
            status += f'\nPreparation: {preparation}'
            if identity is None: return f'{label}: {status}\nLoaded: {path}\nSHA-256: unavailable'
            return (f'{label}: {status}\nLoaded: {path}\nLoad ID: {getattr(self.pipeline, key + "_id")}\n'
                    f'SHA-256: {identity.sha256 or identity.fingerprint_status}\n'
                    f'Architecture: {identity.architecture or "unavailable"}; parameters: {identity.parameters if identity.parameters is not None else "unavailable"}')
        cell = describe('Cell recognition', 'cell')
        if self.pipeline.cell is not None:
            loaded = self.pipeline.cell
            cell += (f'\nCheckpoint architecture: {loaded.spec.architecture}; '
                     f'device: {next(loaded.model.parameters()).device}; '
                     f'epoch: {loaded.metadata.get("epoch", "unavailable")}; '
                     f'extraction: {loaded.metadata.get("extraction_implementation", "unavailable")}')
        numeric = describe('Numeric recognition', 'numeric')
        if self.pipeline.numeric is not None:
            loaded = self.pipeline.numeric
            numeric += (f'\nCheckpoint architecture: {loaded.metadata.get("architecture", "unavailable")}; '
                        f'device: {next(loaded.model.parameters()).device}; '
                        f'epoch: {loaded.metadata.get("epoch", "unavailable")}')
        self.model_controls.loaded.setText(describe('YOLO', 'yolo') + '\n\n' + describe('PhaseGridUNet', 'phase') + '\n\n' + cell + '\n\n' + numeric)
        self.update_action_states()
