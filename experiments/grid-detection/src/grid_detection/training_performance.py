"""Lightweight, versioned observations of the native Ultralytics training loop."""
import json
import math
import os
import time
import warnings
from functools import wraps
from pathlib import Path

SCHEMA_VERSION = 3


def _validate_performance(data):
    """Validate the current timing contract and its non-overlapping totals."""
    def duration(value, label):
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(f"invalid {label}")

    if not isinstance(data, dict):
        raise ValueError('expected object')
    if type(data.get('schema_version')) is not int or data['schema_version'] != SCHEMA_VERSION:
        raise ValueError('unsupported performance schema')
    if data.get('status') not in ('partial', 'complete'):
        raise ValueError('invalid status')
    if data.get('backend') is not None and not isinstance(data['backend'], str):
        raise ValueError('invalid backend')
    if 'definitions' in data and not isinstance(data['definitions'], dict):
        raise ValueError('invalid definitions')
    for key in ('invocation_seconds', 'training_call_seconds'):
        duration(data.get(key), key)
    params = data.get('model_parameters')
    if params is not None and (type(params) is not int or params < 0):
        raise ValueError('invalid model parameters')
    epochs = data.get('epochs')
    if not isinstance(epochs, list):
        raise ValueError('invalid epochs')
    previous = 0
    for record in epochs:
        if not isinstance(record, dict):
            raise ValueError('invalid epoch record')
        epoch = record.get('epoch')
        if type(epoch) is not int or epoch <= previous:
            raise ValueError('epochs must be positive, unique and ordered')
        previous = epoch
        keys = ('epoch_seconds', 'training_seconds', 'validation_seconds', 'checkpoint_seconds',
                'other_seconds', 'loader_wait_seconds', 'preprocess_seconds', 'optimizer_seconds',
                'batch_work_seconds', 'other_training_seconds')
        for key in keys:
            duration(record.get(key), key)
        total, training = record.get('epoch_seconds'), record.get('training_seconds')
        if total is not None and training is not None and training > total:
            raise ValueError('training duration exceeds epoch duration')
        parts = [record.get(k) for k in ('training_seconds', 'validation_seconds', 'checkpoint_seconds', 'other_seconds')]
        if all(v is not None for v in parts) and (total is None or not math.isclose(sum(parts), total, abs_tol=1e-7)):
            raise ValueError('invalid epoch accounting')
        parts = [record.get(k) for k in ('loader_wait_seconds', 'preprocess_seconds', 'optimizer_seconds',
                                         'batch_work_seconds', 'other_training_seconds')]
        if all(v is not None for v in parts) and (training is None or not math.isclose(sum(parts), training, abs_tol=1e-7)):
            raise ValueError('invalid training accounting')
        for key in ('optimizer_steps', 'completed_batches', 'processed_images'):
            value = record.get(key)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f'invalid {key}')
    phases = data.get('invocation_phases')
    if phases is not None:
        if not isinstance(phases, dict):
            raise ValueError('invalid invocation phases')
        for key, value in phases.items():
            duration(value, key)
        total = data.get('invocation_seconds')
        if total is not None and not math.isclose(sum(v for v in phases.values() if v is not None), total, abs_tol=1e-7):
            raise ValueError('invalid invocation accounting')
    best = data.get('best_epoch')
    if best is not None and (type(best) is not int or best not in {r['epoch'] for r in epochs}):
        raise ValueError('invalid best epoch reference')


def load_performance(path):
    path = Path(path)
    if not path.exists():
        return None, "not recorded"
    try:
        data = json.loads(path.read_text())
        _validate_performance(data)
        return data, None
    except (OSError, ValueError, TypeError) as exc:
        return None, f"invalid performance artifact: {exc}"


class _TimedLoader:
    """Delegate loader behavior while timing each native iterator retrieval."""
    def __init__(self, loader, recorder):
        self._loader, self._recorder = loader, recorder

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def __len__(self):
        return len(self._loader)

    def __iter__(self):
        return _TimedIterator(iter(self._loader), self._recorder)


class _TimedIterator:
    def __init__(self, iterator, recorder):
        self._iterator, self._recorder = iterator, recorder

    def __iter__(self):
        return self

    def __next__(self):
        start = self._recorder.now()
        batch = next(self._iterator)
        self._recorder.add_detail('loader_wait_seconds', self._recorder.now() - start)
        return batch


class PerformanceRecorder:
    """Record monotonic host wall times without synchronizing the accelerator."""
    def __init__(self, path=None, clock=time.monotonic):
        self.path = Path(path) if path is not None else None
        self.clock = clock
        self.started = clock()
        self.current = None
        self.pending_best = None
        self.write_warning = False
        self.data = {"schema_version": SCHEMA_VERSION, "status": "partial", "epochs": [],
                     "backend": None, "invocation_phases": {},
                     "definitions": {
                         "clock": "monotonic host wall time in seconds relative to invocation start; no accelerator synchronization",
                         "invocation_seconds": "training entry through model.train return or failure, before artifact finalization",
                         "dataset_preparation": "entry through dataset validation and optional augmentation check",
                         "yolo_initialization": "YOLO constructor only",
                         "trainer_setup": "native _setup_train method only; constructor and model construction are other invocation overhead",
                         "training_seconds": "epoch-start callback to train-epoch-end callback, including loading and augmentation",
                         "epoch_seconds": "epoch-start callback to fit-epoch-end callback; excludes between-epoch work",
                         "validation": "native trainer.validate method inside an epoch",
                         "checkpoint": "native trainer.save_model method inside an epoch; excludes callbacks",
                         "final_evaluation_cleanup": "native final_eval entry to trainer.train return, including cleanup and teardown",
                         "other_epoch": "epoch duration less training, validation and checkpoint method durations",
                         "other_invocation": "invocation duration less classified intervals; includes failed or retried attempts",
                         "loader_wait_seconds": "host time in successful next calls on the native training loader iterator; includes lazy worker startup, not worker processing or disk time",
                         "preprocess_seconds": "host time in native preprocess_batch",
                         "optimizer_seconds": "host time in native optimizer_step including scaler, clipping and EMA",
                         "batch_work_seconds": "batch-start to batch-end recorder callbacks less preprocessing and optimizer time; includes host control, forward, backward and logging",
                         "other_training_seconds": "coarse training duration less measured loader wait, preprocess, optimizer and batch work; null when incomplete",
                         "image_counts": "batch img shape[0] observed at preprocessing and counted on batch-end callback; completed epochs only"}}
        self.save()

    def now(self):
        return self.clock() - self.started

    def bind(self, path):
        self.path = Path(path)
        self.save()

    def save(self):
        if self.path is None:
            return
        temporary = self.path.with_suffix('.json.tmp')
        try:
            temporary.write_text(json.dumps(self.data, indent=2, allow_nan=False) + '\n')
            os.replace(temporary, self.path)
        except (OSError, ValueError, TypeError) as exc:
            if not self.write_warning:
                warnings.warn(f"Could not save performance observations: {exc}", RuntimeWarning)
                self.write_warning = True

    def interval(self, name, start, end):
        phases = self.data['invocation_phases']
        phases[name] = phases.get(name, 0.0) + end - start

    def attach(self, trainer):
        """Wrap native methods on this trainer instance; callback order stays unchanged."""
        for method, phase in (('_setup_train', 'trainer_setup'), ('validate', 'validation'),
                              ('save_model', 'checkpoint'), ('final_eval', 'final_evaluation_cleanup')):
            original = getattr(trainer, method)
            @wraps(original)
            def wrapped(*args, _original=original, _phase=phase, **kwargs):
                start = self.now()
                if _phase == 'final_evaluation_cleanup':
                    self.final_started = start
                try:
                    return _original(*args, **kwargs)
                finally:
                    end = self.now()
                    if _phase == 'trainer_setup':
                        self.interval(_phase, start, end)
                    elif _phase in ('validation', 'checkpoint') and self.current is not None:
                        self.current['_' + _phase + '_seconds'] += end - start
            setattr(trainer, method, wrapped)
        if hasattr(trainer, 'get_dataloader'):
            original_loader = trainer.get_dataloader
            @wraps(original_loader)
            def get_dataloader(*args, **kwargs):
                loader = original_loader(*args, **kwargs)
                mode = kwargs.get('mode', args[3] if len(args) > 3 else 'train')
                return _TimedLoader(loader, self) if mode == 'train' else loader
            trainer.get_dataloader = get_dataloader
            self.loader_instrumented = True
        for method, key in (('preprocess_batch', 'preprocess_seconds'), ('optimizer_step', 'optimizer_seconds')):
            if not hasattr(trainer, method):
                continue
            original = getattr(trainer, method)
            @wraps(original)
            def detailed(*args, _original=original, _key=key, **kwargs):
                active = self.current is not None and self.current.get('_batch_start') is not None
                start = self.now() if active else None
                if active and _key == 'preprocess_seconds':
                    batch = args[0] if args else kwargs.get('batch')
                    try:
                        count = batch['img'].shape[0]
                        self.current['_batch_images'] = int(count) if count >= 0 else None
                    except (AttributeError, KeyError, TypeError, IndexError, ValueError):
                        self.current['_batch_images'] = None
                try:
                    result = _original(*args, **kwargs)
                finally:
                    if active:
                        self.add_detail(_key, self.now() - start)
                if active and _key == 'optimizer_seconds':
                    self.current['optimizer_steps'] += 1
                return result
            setattr(trainer, method, detailed)
            setattr(self, method + '_instrumented', True)
        original_train = trainer.train
        @wraps(original_train)
        def train(*args, **kwargs):
            try:
                return original_train(*args, **kwargs)
            finally:
                if hasattr(self, 'final_started'):
                    self.interval('final_evaluation_cleanup', self.final_started, self.now())
                    del self.final_started
        trainer.train = train
        self.instrumented = True

    def start(self, trainer):
        self.data['backend'] = getattr(trainer.device, 'type', str(trainer.device).split(':')[0])
        try:
            self.data['model_parameters'] = sum(p.numel() for p in trainer.model.parameters())
            self.data['model_parameters_semantics'] = 'initialized unfused training model, all parameters'
        except (AttributeError, TypeError):
            pass

    def add_detail(self, key, elapsed):
        if self.current is not None and not self.current.get('_training_ended', False):
            self.current[key] += elapsed

    def batch_start(self, trainer):
        if self.current is not None:
            if self.current.get('_batch_start') is not None:
                self.current['_counts_available'] = False
            self.current['_batch_start'] = self.now()
            self.current['_batch_images'] = None
            self.current['_batch_nested_start'] = (self.current['preprocess_seconds'] + self.current['optimizer_seconds'])

    def batch_end(self, trainer):
        r = self.current
        if r is None:
            return
        if r.get('_batch_start') is None:
            r['_counts_available'] = False
            return
        elapsed = self.now() - r['_batch_start']
        nested = r['preprocess_seconds'] + r['optimizer_seconds'] - r['_batch_nested_start']
        r['batch_work_seconds'] += max(0.0, elapsed - nested)
        r['completed_batches'] += 1
        if r['_batch_images'] is None:
            r['_counts_available'] = False
        else:
            r['processed_images'] += r['_batch_images']
        r['_batch_start'] = None

    def epoch_start(self, trainer):
        self.pending_best = None
        start = self.now()
        self.current = {'epoch': trainer.epoch + 1, '_epoch_start': start,
                        '_validation_seconds': 0.0, '_checkpoint_seconds': 0.0,
                        'loader_wait_seconds': 0.0, 'preprocess_seconds': 0.0, 'optimizer_seconds': 0.0,
                        'batch_work_seconds': 0.0, 'optimizer_steps': 0, 'completed_batches': 0,
                        'processed_images': 0, '_counts_available': True, '_batch_start': None}

    def epoch_train_end(self, trainer):
        if self.current is not None:
            end = self.now()
            self.current['_training_ended'] = True
            self.current['training_seconds'] = end - self.current['_epoch_start']

    def model_save(self, trainer):
        best = getattr(trainer, 'best', None)
        fitness = getattr(trainer, 'fitness', None)
        if (fitness is not None and fitness == getattr(trainer, 'best_fitness', None)
                and best is not None and best.is_file()):
            self.pending_best = trainer.epoch + 1

    def epoch_end(self, trainer):
        if self.current is None or self.current['epoch'] != trainer.epoch + 1:
            return
        r = self.current
        complete_batch = r.get('_batch_start') is None
        detail_available = (getattr(self, 'loader_instrumented', False)
                            and getattr(self, 'preprocess_batch_instrumented', False)
                            and getattr(self, 'optimizer_step_instrumented', False)
                            and complete_batch and r.get('training_seconds') is not None)
        if not detail_available:
            for key in ('loader_wait_seconds', 'preprocess_seconds', 'optimizer_seconds', 'batch_work_seconds'):
                r[key] = None
        if not getattr(self, 'optimizer_step_instrumented', False):
            r['optimizer_steps'] = None
        if not complete_batch or not getattr(self, 'preprocess_batch_instrumented', False) or not r['_counts_available'] or not r['completed_batches']:
            r['completed_batches'] = r['processed_images'] = None
        parts = [r[k] for k in ('loader_wait_seconds', 'preprocess_seconds', 'optimizer_seconds', 'batch_work_seconds')]
        r['other_training_seconds'] = max(0.0, r['training_seconds'] - sum(parts)) if all(v is not None for v in parts) else None
        r['epoch_seconds'] = self.now() - r['_epoch_start']
        available = getattr(self, 'instrumented', False)
        for phase in ('validation', 'checkpoint'):
            r[phase + '_seconds'] = r['_' + phase + '_seconds'] if available else None
        for key in list(r):
            if key.startswith('_'):
                del r[key]
        parts = [r.get('training_seconds'), r['validation_seconds'], r['checkpoint_seconds']]
        r['other_seconds'] = max(0.0, r['epoch_seconds'] - sum(parts)) if all(v is not None for v in parts) else None
        self.data['epochs'].append(r)
        if self.pending_best == r['epoch']:
            self.data['best_epoch'] = self.pending_best
        self.current = None
        self.save()

    def finish(self, complete):
        if self.pending_best is not None and self.current is not None:
            self.data.pop('best_epoch', None)
        end = self.now()
        self.data['invocation_seconds'] = end
        if hasattr(self, 'call_started'):
            self.data['training_call_seconds'] = getattr(self, 'call_ended', end) - self.call_started
        totals = dict(self.data['invocation_phases'])
        for key in ('dataset_preparation', 'yolo_initialization', 'trainer_setup', 'final_evaluation_cleanup'):
            totals.setdefault(key, None)
        for key in ('training', 'validation', 'checkpoint', 'other'):
            values = [r.get(key + '_seconds') for r in self.data['epochs']]
            totals['epoch_' + key] = sum(values) if values and all(v is not None for v in values) else None
        known = sum(v for v in totals.values() if v is not None)
        totals['other_invocation'] = max(0.0, end - known)
        self.data['invocation_phases'] = totals
        self.data['status'] = 'complete' if complete else 'partial'
        self.save()
