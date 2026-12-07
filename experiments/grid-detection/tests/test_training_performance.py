import json
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pytest

from grid_detection import training_performance as perf
from grid_detection.training_analysis import (native_durations, plot_history, plot_epoch_breakdown,
                                              plot_invocation_breakdown, plot_throughput, performance_values)


def test_recorder_boundaries_and_partial_persistence(tmp_path):
    now = [0.0]
    recorder = perf.PerformanceRecorder(tmp_path / 'performance.json', clock=lambda: now[0])
    trainer = SimpleNamespace(device=SimpleNamespace(type='cpu'), epoch=0,
                              model=SimpleNamespace(parameters=lambda: []))
    recorder.start(trainer)
    now[0] = 3
    recorder.epoch_start(trainer)
    now[0] = 8
    recorder.epoch_train_end(trainer)
    now[0] = 12
    recorder.epoch_end(trainer)
    saved, warning = perf.load_performance(recorder.path)
    assert warning is None
    assert saved['status'] == 'partial'
    assert saved['epochs'][0]['epoch'] == 1
    assert saved['epochs'][0]['training_seconds'] == 5
    assert saved['epochs'][0]['epoch_seconds'] == 9
    assert 'memory' not in saved['epochs'][0]
    assert not any('memory' in key for key in saved)
    assert 'sampling_interval_seconds' not in saved
    assert 'intervals' not in saved
    assert not any('start' in key or 'end' in key or 'interval' in key for key in saved['epochs'][0])
    assert 'completed_epoch_images' not in saved
    now[0] = 14
    recorder.finish(False)
    assert json.loads(recorder.path.read_text())['invocation_seconds'] == 14


def test_invalid_and_unsupported_artifacts(tmp_path):
    p = tmp_path / 'performance.json'
    assert perf.load_performance(p)[1] == 'not recorded'
    p.write_text('{')
    assert 'invalid' in perf.load_performance(p)[1]
    p.write_text('{"schema_version": 99, "epochs": []}')
    assert 'unsupported' in perf.load_performance(p)[1]


def test_history_and_native_timing(tmp_path):
    history = [{'epoch': str(i), 'time': str(t), 'train/box_loss': '.5', 'val/box_loss': '.6',
                'train/cls_loss': '.4', 'val/cls_loss': '.5', 'metrics/precision(B)': '.3',
                'metrics/mAP50(B)': '.4', 'lr/pg0': '.001'} for i, t in [(1, 10), (2, 30)]]
    run = SimpleNamespace(history=history, performance=None, dataset_config={'train': 10})
    assert native_durations(history) == [10, 20]
    fig = plot_history(run)
    assert len(fig.axes) == 5
    assert len(fig.axes[0].lines) == 2
    assert plot_epoch_breakdown(run) is not None
    plt.close('all')


@pytest.mark.parametrize('change', [
    {'status': 'unknown'}, {'backend': []}, {'epochs': {}},
    {'epochs': [None]}, {'epochs': [{'epoch': 0}]},
    {'epochs': [{'epoch': 2}, {'epoch': 1}]},
    {'epochs': [{'epoch': 1}, {'epoch': 1}]},
    {'epochs': [{'epoch': 1, 'epoch_seconds': -1}]},
    {'epochs': [{'epoch': 1, 'epoch_seconds': float('nan')}]},
    {'epochs': [{'epoch': 1, 'epoch_seconds': 1, 'training_seconds': 2}]},
    {'model_parameters': True}, {'best_epoch': 2},
    {'invocation_seconds': float('inf')},
])
def test_nested_invalid_performance_is_reported(tmp_path, change):
    data = {'schema_version': 3, 'status': 'partial', 'epochs': [{'epoch': 1}]}
    data.update(change)
    path = tmp_path / 'performance.json'
    path.write_text(json.dumps(data))
    artifact, warning = perf.load_performance(path)
    assert artifact is None
    assert 'invalid' in warning


@pytest.mark.parametrize('version', [1, 2, 4, 5])
def test_old_performance_schema_is_unsupported(tmp_path, version):
    path = tmp_path / 'performance.json'
    path.write_text(json.dumps({'schema_version': version, 'status': 'partial', 'epochs': []}))
    assert 'unsupported' in perf.load_performance(path)[1]


def test_best_checkpoint_replacement_ties_and_missing(tmp_path):
    rec = perf.PerformanceRecorder(tmp_path / 'performance.json')
    trainer = SimpleNamespace(device=SimpleNamespace(type='cpu'), epoch=0,
                              model=SimpleNamespace(parameters=lambda: []),
                              best=tmp_path / 'best.pt', fitness=.5, best_fitness=.5)
    rec.start(trainer)
    rec.epoch_start(trainer)
    rec.model_save(trainer)  # no file: no reliable checkpoint
    rec.epoch_end(trainer)
    assert 'best_epoch' not in rec.data
    trainer.best.write_bytes(b'checkpoint')
    for epoch, fitness, best in [(1, .6, .6), (2, .6, .6), (3, .5, .6), (4, .7, .7)]:
        trainer.epoch, trainer.fitness, trainer.best_fitness = epoch, fitness, best
        rec.epoch_start(trainer)
        rec.model_save(trainer)
        rec.epoch_end(trainer)
        assert rec.data['best_epoch'] == {1: 2, 2: 3, 3: 3, 4: 5}[epoch]
    rec.finish(True)
    assert perf.load_performance(rec.path)[1] is None


def test_best_pending_when_interrupted_is_not_persisted(tmp_path):
    rec = perf.PerformanceRecorder(tmp_path / 'performance.json')
    best = tmp_path / 'best.pt'
    best.touch()
    trainer = SimpleNamespace(device=SimpleNamespace(type='cpu'), epoch=0, best=best,
                              fitness=1, best_fitness=1, model=SimpleNamespace(parameters=lambda: []))
    rec.start(trainer)
    rec.epoch_start(trainer)
    rec.model_save(trainer)
    rec.finish(False)
    data, warning = perf.load_performance(rec.path)
    assert warning is None and 'best_epoch' not in data


def test_history_labels_and_empty_metrics():
    history = [{'epoch': '1', 'train/cls_loss': '1', 'val/cls_loss': '2',
                'metrics/precision(B)': '.2', 'metrics/recall(B)': '.3'}]
    fig = plot_history(SimpleNamespace(history=history, performance=None))
    assert fig.axes[0].get_title() == 'Classification loss'
    assert [text.get_text() for text in fig.axes[1].get_legend().get_texts()] == ['Precision', 'Recall']
    assert plot_history(SimpleNamespace(history=[{'epoch': '1'}], performance=None)) is None
    plt.close('all')


def test_timing_report_uses_saved_observations(capsys):
    from grid_detection.training_analysis import performance_report
    records = [{'epoch': 1, 'epoch_seconds': 3, 'training_seconds': 2, 'processed_images': 8}]
    run = SimpleNamespace(history=[{'epoch': '1'}], performance={'epochs': records, 'invocation_seconds': 4},
                          performance_warning=None)
    performance_report(run)
    out = capsys.readouterr().out
    assert '8 (actual counts' in out
    assert '4.00 images/s' in out
    assert '2.00 images/s' in out
    assert len(plot_epoch_breakdown(run).axes) == 1
    plt.close('all')


def test_summary_uses_requested_and_native_saved_settings(tmp_path, capsys):
    from grid_detection.training_analysis import summary
    run = SimpleNamespace(directory=tmp_path / 'run', dataset_root=tmp_path / 'dataset',
        metadata={'dataset_name': 'dataset', 'model_initialization': 'model.pt',
                  'training_options': {'imgsz': 1280, 'batch': 8, 'epochs': 100},
                  'resolved_device': 'cuda:1', 'resolved_amp': True, 'resolved_workers': 4,
                  'versions': {'pytorch': '2.15', 'ultralytics': '8.4'}},
        args={'imgsz': 640, 'batch': 4, 'epochs': 20}, performance={'model_parameters': 123},
        history=[{'epoch': '1'}], best_path=tmp_path / 'best.pt', last_path=tmp_path / 'last.pt')
    summary(run)
    output = capsys.readouterr().out
    assert 'requested image size: 1280; requested batch: 8; requested epochs: 100' in output
    assert 'Native saved arguments: image size=640, batch=4, epochs=20' in output
    assert 'best epoch: —' in output
    assert 'Resolved device: cuda:1; AMP: True; workers: 4; model parameters: 123' in output
    assert 'Saved versions: PyTorch 2.15; Ultralytics 8.4' in output


def test_optional_artifact_write_failure_does_not_interrupt(tmp_path, monkeypatch):
    def fail(*args, **kwargs): raise OSError('read-only')
    monkeypatch.setattr(perf.os, 'replace', fail)
    with pytest.warns(RuntimeWarning, match='Could not save'):
        recorder = perf.PerformanceRecorder(tmp_path / 'performance.json')
    recorder.finish(False)


def test_wrapped_phase_accounting_and_final_evaluation(tmp_path):
    now = [0.0]
    recorder = perf.PerformanceRecorder(tmp_path / 'performance.json', clock=lambda: now[0])

    class Trainer:
        epoch = 0
        device = 'cpu'
        def _setup_train(self): now[0] += 2
        def validate(self): now[0] += 3
        def save_model(self): now[0] += 1
        def final_eval(self): now[0] += 4
        def train(self):
            self._setup_train()
            recorder.epoch_start(self)
            now[0] += 5
            recorder.epoch_train_end(self)
            self.validate()
            self.save_model()
            now[0] += 2
            recorder.epoch_end(self)
            self.epoch = 1
            recorder.epoch_start(self)
            now[0] += 2
            recorder.epoch_train_end(self)
            recorder.epoch_end(self)
            self.final_eval()
            now[0] += 1

    trainer = Trainer()
    recorder.attach(trainer)
    trainer.train()
    recorder.finish(True)
    first, second = recorder.data['epochs']
    assert (first['training_seconds'], first['validation_seconds'], first['checkpoint_seconds'], first['other_seconds']) == (5, 3, 1, 2)
    assert first['epoch_seconds'] == 11
    assert second['validation_seconds'] == second['checkpoint_seconds'] == 0
    assert recorder.data['invocation_phases']['final_evaluation_cleanup'] == 5
    assert sum(v for v in recorder.data['invocation_phases'].values() if v is not None) == recorder.data['invocation_seconds']
    assert perf.load_performance(recorder.path)[1] is None


def test_missing_wrapper_and_interruption_are_unavailable(tmp_path):
    now = [0.0]
    recorder = perf.PerformanceRecorder(tmp_path / 'performance.json', clock=lambda: now[0])
    trainer = SimpleNamespace(epoch=0)
    recorder.epoch_start(trainer)
    now[0] = 2
    recorder.epoch_train_end(trainer)
    now[0] = 3
    recorder.epoch_end(trainer)
    assert recorder.data['epochs'][0]['validation_seconds'] is None
    assert recorder.data['epochs'][0]['other_seconds'] is None
    trainer.epoch = 1
    recorder.epoch_start(trainer)
    now[0] = 5
    recorder.finish(False)
    assert recorder.data['status'] == 'partial'
    assert len(recorder.data['epochs']) == 1
    assert recorder.data['invocation_phases']['other_invocation'] == 3


def test_detailed_training_timing_and_actual_batch_counts(tmp_path):
    now = [0.0]
    recorder = perf.PerformanceRecorder(tmp_path / 'performance.json', clock=lambda: now[0])
    class Batch:
        def __init__(self, size): self.shape = (size, 3, 4, 4)
    class Loader:
        dataset = 'dataset'
        def __len__(self): return 2
        def reset(self): self.reset_called = True
        def __iter__(self):
            for size in (4, 1):
                now[0] += 1
                yield {'img': Batch(size)}
    class Trainer:
        epoch = 0
        def _setup_train(self): pass
        def validate(self): pass
        def save_model(self): pass
        def final_eval(self): pass
        def train(self): pass
        def get_dataloader(self, *args, **kwargs): return Loader()
        def preprocess_batch(self, batch):
            now[0] += 2
            return batch
        def optimizer_step(self): now[0] += 3
    trainer = Trainer()
    recorder.attach(trainer)
    loader = trainer.get_dataloader(mode='train')
    assert len(loader) == 2 and loader.dataset == 'dataset'
    loader.reset()
    assert loader.reset_called
    recorder.epoch_start(trainer)
    for index, batch in enumerate(loader):
        recorder.batch_start(trainer)
        assert trainer.preprocess_batch(batch) is batch
        now[0] += 4
        if index == 1: trainer.optimizer_step()
        recorder.batch_end(trainer)
    recorder.epoch_train_end(trainer)
    recorder.epoch_end(trainer)
    recorder.finish(True)
    r = recorder.data['epochs'][0]
    assert (r['completed_batches'], r['processed_images'], r['optimizer_steps']) == (2, 5, 1)
    assert (r['loader_wait_seconds'], r['preprocess_seconds'], r['optimizer_seconds'], r['batch_work_seconds']) == (2, 4, 3, 8)
    assert sum(r[k] for k in ('loader_wait_seconds', 'preprocess_seconds', 'optimizer_seconds', 'batch_work_seconds', 'other_training_seconds')) == r['training_seconds']
    assert sum(record['processed_images'] for record in recorder.data['epochs']) == 5
    assert perf.load_performance(recorder.path)[1] is None


def test_interrupted_batch_count_is_unavailable(tmp_path):
    recorder = perf.PerformanceRecorder(tmp_path / 'performance.json')
    trainer = SimpleNamespace(epoch=0)
    recorder.epoch_start(trainer)
    recorder.batch_start(trainer)
    recorder.epoch_train_end(trainer)
    recorder.epoch_end(trainer)
    record = recorder.data['epochs'][0]
    assert record['processed_images'] is None
    assert record['other_training_seconds'] is None


def test_retried_epoch_does_not_count_abandoned_attempt(tmp_path):
    now = [0.0]
    recorder = perf.PerformanceRecorder(tmp_path / 'performance.json', clock=lambda: now[0])
    recorder.loader_instrumented = recorder.preprocess_batch_instrumented = recorder.optimizer_step_instrumented = True
    trainer = SimpleNamespace(epoch=0)
    recorder.epoch_start(trainer)
    recorder.batch_start(trainer)
    recorder.current['_batch_images'] = 9
    now[0] = 1
    recorder.batch_end(trainer)
    recorder.epoch_start(trainer)
    recorder.batch_start(trainer)
    recorder.current['_batch_images'] = 2
    now[0] = 2
    recorder.batch_end(trainer)
    recorder.epoch_train_end(trainer)
    recorder.epoch_end(trainer)
    trainer.epoch = 1
    recorder.epoch_start(trainer)
    recorder.batch_start(trainer)
    recorder.current['_batch_images'] = 3
    now[0] = 3
    recorder.batch_end(trainer)
    recorder.epoch_train_end(trainer)
    recorder.epoch_end(trainer)
    recorder.finish(True)
    assert [r['processed_images'] for r in recorder.data['epochs']] == [2, 3]
    assert sum(record['processed_images'] for record in recorder.data['epochs']) == 5
    assert recorder.data['invocation_phases']['other_invocation'] >= 1


def test_aggregate_throughput_uses_total_images_over_total_time():
    run = SimpleNamespace(performance={'invocation_seconds': 40, 'epochs': [
        {'epoch': 1, 'processed_images': 10, 'training_seconds': 2, 'epoch_seconds': 4},
        {'epoch': 2, 'processed_images': 10, 'training_seconds': 8, 'epoch_seconds': 16}]})
    values = performance_values(run)
    assert values['images'] == 20
    assert values['training_rate'] == 2
    assert values['epoch_rate'] == 1
    assert values['invocation_rate'] == .5
    assert values['mean_epoch'] == values['median_epoch'] == 10


def test_missing_counts_are_not_estimated_or_treated_as_zero(capsys):
    from grid_detection.training_analysis import performance_report
    run = SimpleNamespace(performance={'status': 'partial', 'invocation_seconds': 10, 'epochs': [
        {'epoch': 1, 'processed_images': None, 'epoch_seconds': 3, 'training_seconds': 2}]},
        history=[{'epoch': '1'}], performance_warning=None)
    values = performance_values(run)
    assert values['images'] is values['training_rate'] is values['invocation_rate'] is None
    performance_report(run)
    assert 'unavailable' in capsys.readouterr().out
    assert plot_throughput(run) is None
    fig = plot_epoch_breakdown(run)
    assert fig.axes[0].get_legend_handles_labels()[1] == ['Epoch total (components unavailable)']
    plt.close('all')


def test_invocation_and_epoch_breakdowns_reconcile():
    record = {'epoch': 1, 'epoch_seconds': 10, 'training_seconds': 7,
              'loader_wait_seconds': 1, 'preprocess_seconds': 1, 'batch_work_seconds': 3,
              'optimizer_seconds': 1, 'other_training_seconds': 1,
              'validation_seconds': 1, 'checkpoint_seconds': 1, 'other_seconds': 1,
              'processed_images': 8}
    phases = {'dataset_preparation': 1, 'yolo_initialization': 1, 'trainer_setup': 1,
              'epoch_training': 7, 'epoch_validation': 1, 'epoch_checkpoint': 1,
              'epoch_other': 1, 'final_evaluation_cleanup': 1, 'other_invocation': 1}
    run = SimpleNamespace(performance={'epochs': [record], 'invocation_seconds': 15,
                                      'invocation_phases': phases, 'best_epoch': 1})
    from grid_detection.training_analysis import _epoch_parts
    assert sum(_epoch_parts(record).values()) == record['epoch_seconds']
    assert sum(phases.values()) == run.performance['invocation_seconds']
    assert plot_invocation_breakdown(run) is not None
    assert plot_epoch_breakdown(run) is not None
    assert plot_throughput(run) is not None
    plt.close('all')


def test_coarse_epoch_fallback_uses_training_phase():
    from grid_detection.training_analysis import _epoch_parts
    parts = _epoch_parts({'training_seconds': 4, 'validation_seconds': 2,
                          'checkpoint_seconds': 1, 'other_seconds': 1})
    assert parts == {'epoch_training': 4, 'epoch_validation': 2,
                     'epoch_checkpoint': 1, 'epoch_other': 1}


def test_missing_batch_callbacks_are_unavailable_even_when_instrumented(tmp_path):
    recorder = perf.PerformanceRecorder(tmp_path / 'performance.json')
    recorder.preprocess_batch_instrumented = True
    trainer = SimpleNamespace(epoch=0)
    recorder.epoch_start(trainer)
    recorder.epoch_train_end(trainer)
    recorder.epoch_end(trainer)
    record = recorder.data['epochs'][0]
    assert record['processed_images'] is None
    assert record['completed_batches'] is None


def test_epoch_phase_table_uses_total_counts_and_external_legend(capsys):
    records = [
        {'epoch': 1, 'epoch_seconds': 10, 'loader_wait_seconds': 2, 'preprocess_seconds': 1,
         'batch_work_seconds': 3, 'optimizer_seconds': 1, 'other_training_seconds': 1,
         'validation_seconds': 1, 'checkpoint_seconds': 0, 'other_seconds': 1,
         'completed_batches': 2, 'optimizer_steps': 1},
        {'epoch': 2, 'epoch_seconds': 10, 'loader_wait_seconds': 2, 'preprocess_seconds': 1,
         'batch_work_seconds': 3, 'optimizer_seconds': 1, 'other_training_seconds': 1,
         'validation_seconds': 1, 'checkpoint_seconds': 0, 'other_seconds': 1,
         'completed_batches': 6, 'optimizer_steps': 3},
    ]
    run = SimpleNamespace(performance={'epochs': records, 'best_epoch': 2})
    fig = plot_epoch_breakdown(run)
    output = capsys.readouterr().out
    assert '0.5000 / batch' in output
    assert '0.5000 / step' in output
    assert 'Completed epoch time' in output and '100.0%' in output
    labels = fig.axes[0].get_legend_handles_labels()[1]
    assert 'Best epoch: 2 (best checkpoint)' in labels
    plt.close(fig)


def test_epoch_phase_table_handles_missing_counts_and_mixed_phases(capsys):
    from grid_detection.training_analysis import print_epoch_phase_summary
    detailed = {'epoch_seconds': 7, 'loader_wait_seconds': 1, 'preprocess_seconds': 1,
                'batch_work_seconds': 1, 'optimizer_seconds': 1, 'other_training_seconds': 1,
                'validation_seconds': 1, 'checkpoint_seconds': 1, 'other_seconds': 0,
                'completed_batches': None, 'optimizer_steps': 0}
    print_epoch_phase_summary([detailed])
    assert '—' in capsys.readouterr().out
    print_epoch_phase_summary([detailed, {'epoch_seconds': 4, 'training_seconds': 4,
                                          'validation_seconds': 0, 'checkpoint_seconds': 0,
                                          'other_seconds': 0}])
    assert 'mixed' in capsys.readouterr().out
