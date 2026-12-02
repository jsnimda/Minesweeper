"""Lightweight, versioned observations of the native Ultralytics training loop."""
import json
import math
import os
import time
import warnings
from pathlib import Path

import torch

SCHEMA_VERSION = 1


def _validate_performance(data):
    """Validate fields consumed by analysis; absent optional observations stay absent."""
    def duration(value, label):
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(f"invalid {label}")

    def memory(value, label):
        if value is None:
            return
        if not isinstance(value, dict):
            raise ValueError(f"invalid {label}")
        for key, amount in value.items():
            if not isinstance(key, str) or (amount is not None and (type(amount) is not int or amount < 0)):
                raise ValueError(f"invalid {label} measurement")

    if not isinstance(data, dict):
        raise ValueError("expected object")
    if type(data.get('schema_version')) is not int or data['schema_version'] != SCHEMA_VERSION:
        raise ValueError("unsupported performance schema")
    if data.get('status') not in ('partial', 'complete'):
        raise ValueError("invalid status")
    if data.get('backend') is not None and not isinstance(data['backend'], str):
        raise ValueError("invalid backend")
    if 'definitions' in data and not isinstance(data['definitions'], dict):
        raise ValueError("invalid definitions")
    duration(data.get('invocation_seconds'), 'invocation duration')
    duration(data.get('sampling_interval_seconds'), 'sampling interval')
    params = data.get('model_parameters')
    if params is not None and (type(params) is not int or params < 0):
        raise ValueError("invalid model parameters")
    for key in ('memory_overall', 'memory_last_sample'):
        memory(data.get(key), key)
    epochs = data.get('epochs')
    if not isinstance(epochs, list):
        raise ValueError("invalid epochs")
    last = 0
    seen = set()
    for record in epochs:
        if not isinstance(record, dict):
            raise ValueError("invalid epoch record")
        epoch = record.get('epoch')
        if type(epoch) is not int or epoch <= last:
            raise ValueError("epochs must be positive, unique and ordered")
        last = epoch
        seen.add(epoch)
        total, phase = record.get('epoch_seconds'), record.get('training_seconds')
        duration(total, 'epoch duration')
        duration(phase, 'training duration')
        if total is not None and phase is not None and phase > total:
            raise ValueError("training duration exceeds epoch duration")
        memory(record.get('memory'), 'epoch memory')
    best = data.get('best_epoch')
    if best is not None and (type(best) is not int or best not in seen):
        raise ValueError("invalid best epoch reference")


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


def _rss():
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except Exception:
        return None


class PerformanceRecorder:
    """Sample memory in callbacks; do not retain tensors or synchronize devices."""
    def __init__(self, path, clock=time.monotonic, interval=5.0):
        self.path, self.clock, self.interval = Path(path), clock, interval
        self.started = clock()
        self.last_sample = None
        self.current = None
        self.overall = {}
        self.pending_best = None
        self.write_warning = False
        self.data = {"schema_version": SCHEMA_VERSION, "status": "partial", "epochs": [],
                     "sampling_interval_seconds": interval, "backend": None,
                     "definitions": {
                         "invocation_seconds": "recorder creation before callback registration to model.train return; includes training setup and final evaluation, excludes YOLO initialization",
                         "epoch_seconds": "epoch-start callback to fit-epoch-end callback; includes validation and checkpoint saving",
                         "training_seconds": "epoch-start callback to train-epoch-end callback; includes data loading and augmentation",
                         "memory": "bytes; sampled maxima are observations; CUDA peaks are maxima across reset epoch windows, not invocation peaks; RSS is main process only"}}
        self.save()

    def save(self):
        temporary = self.path.with_suffix('.json.tmp')
        try:
            temporary.write_text(json.dumps(self.data, indent=2, allow_nan=False) + '\n')
            os.replace(temporary, self.path)
        except (OSError, ValueError, TypeError) as exc:
            if not self.write_warning:
                warnings.warn(f"Could not save performance observations: {exc}", RuntimeWarning)
                self.write_warning = True

    def start(self, trainer):
        self.device = trainer.device
        self.data['backend'] = getattr(trainer.device, 'type', str(trainer.device).split(':')[0])
        try:
            self.data['model_parameters'] = sum(p.numel() for p in trainer.model.parameters())
            self.data['model_parameters_semantics'] = 'initialized unfused training model, all parameters'
        except (AttributeError, TypeError):
            pass
        self.sample(trainer, force=True)

    def epoch_start(self, trainer):
        self.pending_best = None
        self.current = {'epoch': trainer.epoch + 1, 'memory': {}}
        self.epoch_started = self.clock()
        self.cuda_peak_reset = False
        if self.data['backend'] == 'cuda':
            try:
                torch.cuda.reset_peak_memory_stats(trainer.device)
                self.cuda_peak_reset = True
            except Exception:
                pass
        self.sample(trainer, force=True)

    def sample(self, trainer, force=False):
        now = self.clock()
        if not force and self.last_sample is not None and now - self.last_sample < self.interval:
            return
        self.last_sample = now
        values = {'rss_sampled_max_bytes': _rss()}
        backend = self.data['backend']
        calls = []
        if backend == 'cuda':
            calls = [('cuda_allocated_sampled_max_bytes', lambda: torch.cuda.memory_allocated(self.device)),
                     ('cuda_reserved_sampled_max_bytes', lambda: torch.cuda.memory_reserved(self.device))]
            if self.current is not None and self.cuda_peak_reset:
                calls += [('cuda_peak_allocated_bytes', lambda: torch.cuda.max_memory_allocated(self.device)),
                          ('cuda_peak_reserved_bytes', lambda: torch.cuda.max_memory_reserved(self.device))]
        elif backend == 'mps':
            calls = [('mps_allocated_sampled_max_bytes', lambda: torch.mps.current_allocated_memory()),
                     ('mps_driver_sampled_max_bytes', lambda: torch.mps.driver_allocated_memory())]
        for key, call in calls:
            try:
                values[key] = int(call())
            except Exception:
                pass
        current = {}
        for key, value in values.items():
            if value is None:
                continue
            current[key.replace('_sampled_max_bytes', '_current_bytes')] = value
            self.overall[key] = max(self.overall.get(key, 0), value)
            if self.current is not None:
                memory = self.current['memory']
                memory[key] = max(memory.get(key, 0), value)
        self.data['memory_overall'] = dict(self.overall)
        self.data['memory_last_sample'] = current

    def batch(self, trainer):
        self.sample(trainer)

    def validation(self, validator):
        self.sample(validator, force=False)

    def epoch_train_end(self, trainer):
        self.current['training_seconds'] = self.clock() - self.epoch_started
        self.sample(trainer, force=True)

    def model_save(self, trainer):
        best = getattr(trainer, 'best', None)
        fitness = getattr(trainer, 'fitness', None)
        if (fitness is not None and fitness == getattr(trainer, 'best_fitness', None)
                and best is not None and best.is_file()):
            self.pending_best = trainer.epoch + 1

    def epoch_end(self, trainer):
        if self.current is None or self.current['epoch'] != trainer.epoch + 1:
            return
        self.sample(trainer, force=True)
        self.current['epoch_seconds'] = self.clock() - self.epoch_started
        self.data['epochs'].append(self.current)
        if self.pending_best == self.current['epoch']:
            self.data['best_epoch'] = self.pending_best
        self.current = None
        self.save()

    def train_end(self, trainer):
        # Ultralytics calls this after final evaluation and before its final cleanup.
        self.sample(trainer, force=True)

    def finish(self, complete):
        if self.pending_best is not None and self.current is not None:
            # A checkpoint may have been replaced before its epoch observation was persisted.
            self.data.pop('best_epoch', None)
        self.data['invocation_seconds'] = self.clock() - self.started
        self.data['status'] = 'complete' if complete else 'partial'
        self.save()
