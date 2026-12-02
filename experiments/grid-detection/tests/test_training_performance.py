import json
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pytest

from grid_detection import training_performance as perf
from grid_detection.training_analysis import native_durations, plot_history, plot_performance


def test_recorder_boundaries_and_partial_persistence(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(perf, '_rss', lambda: 100)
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
    assert saved['epochs'][0]['memory']['rss_sampled_max_bytes'] == 100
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


def test_mps_samples_are_not_allocator_peaks(tmp_path, monkeypatch):
    monkeypatch.setattr(perf, '_rss', lambda: None)
    monkeypatch.setattr(perf.torch.mps, 'current_allocated_memory', lambda: 12)
    monkeypatch.setattr(perf.torch.mps, 'driver_allocated_memory', lambda: 24)
    recorder = perf.PerformanceRecorder(tmp_path / 'performance.json')
    trainer = SimpleNamespace(device=SimpleNamespace(type='mps'), epoch=0,
                              model=SimpleNamespace(parameters=lambda: []))
    recorder.start(trainer)
    recorder.epoch_start(trainer)
    memory = recorder.current['memory']
    assert memory['mps_allocated_sampled_max_bytes'] == 12
    assert memory['mps_driver_sampled_max_bytes'] == 24
    assert not any('peak' in key for key in memory)


def test_cuda_peaks_are_reset_per_epoch_and_preserved_overall(tmp_path, monkeypatch):
    monkeypatch.setattr(perf, '_rss', lambda: None)
    values = {'peak': 100}
    monkeypatch.setattr(perf.torch.cuda, 'reset_peak_memory_stats', lambda device: None)
    monkeypatch.setattr(perf.torch.cuda, 'memory_allocated', lambda device: 10)
    monkeypatch.setattr(perf.torch.cuda, 'memory_reserved', lambda device: 20)
    monkeypatch.setattr(perf.torch.cuda, 'max_memory_allocated', lambda device: values['peak'])
    monkeypatch.setattr(perf.torch.cuda, 'max_memory_reserved', lambda device: values['peak'] * 2)
    recorder = perf.PerformanceRecorder(tmp_path / 'performance.json')
    trainer = SimpleNamespace(device=SimpleNamespace(type='cuda'), epoch=0,
                              model=SimpleNamespace(parameters=lambda: []))
    recorder.start(trainer)
    recorder.epoch_start(trainer)
    recorder.epoch_end(trainer)
    values['peak'] = 30
    trainer.epoch = 1
    recorder.epoch_start(trainer)
    recorder.epoch_end(trainer)
    assert recorder.data['epochs'][1]['memory']['cuda_peak_allocated_bytes'] == 30
    assert recorder.data['memory_overall']['cuda_peak_allocated_bytes'] == 100


def test_history_and_native_timing(tmp_path):
    history = [{'epoch': str(i), 'time': str(t), 'train/box_loss': '.5', 'val/box_loss': '.6',
                'train/cls_loss': '.4', 'val/cls_loss': '.5', 'metrics/precision(B)': '.3',
                'metrics/mAP50(B)': '.4', 'lr/pg0': '.001'} for i, t in [(1, 10), (2, 30)]]
    run = SimpleNamespace(history=history, performance=None, dataset_config={'train': 10})
    assert native_durations(history) == [10, 20]
    fig = plot_history(run)
    assert len(fig.axes) == 5
    assert len(fig.axes[0].lines) == 2
    plot_performance(run)
    plt.close('all')


@pytest.mark.parametrize('change', [
    {'status': 'unknown'}, {'backend': []}, {'epochs': {}},
    {'epochs': [None]}, {'epochs': [{'epoch': 0}]},
    {'epochs': [{'epoch': 2}, {'epoch': 1}]},
    {'epochs': [{'epoch': 1}, {'epoch': 1}]},
    {'epochs': [{'epoch': 1, 'epoch_seconds': -1}]},
    {'epochs': [{'epoch': 1, 'epoch_seconds': float('nan')}]},
    {'epochs': [{'epoch': 1, 'epoch_seconds': 1, 'training_seconds': 2}]},
    {'epochs': [{'epoch': 1, 'memory': []}]},
    {'epochs': [{'epoch': 1, 'memory': {'rss_sampled_max_bytes': -1}}]},
    {'memory_overall': {'mps_driver_sampled_max_bytes': 1.5}},
    {'model_parameters': True}, {'best_epoch': 2},
    {'invocation_seconds': float('inf')},
])
def test_nested_invalid_performance_is_reported(tmp_path, change):
    data = {'schema_version': 1, 'status': 'partial', 'epochs': [{'epoch': 1}]}
    data.update(change)
    path = tmp_path / 'performance.json'
    path.write_text(json.dumps(data))
    artifact, warning = perf.load_performance(path)
    assert artifact is None
    assert 'invalid' in warning


def test_partial_performance_schema_and_old_v1_compatible(tmp_path):
    path = tmp_path / 'performance.json'
    data = {'schema_version': 1, 'status': 'partial', 'epochs': [{'epoch': 1, 'memory': None}],
            'best_epoch': 1, 'model_parameters': None, 'definitions': {'images': 'unavailable'}}
    path.write_text(json.dumps(data))
    assert perf.load_performance(path) == (data, None)


def test_throttled_callbacks_and_forced_short_epoch_samples(tmp_path, monkeypatch):
    now = [0.0]
    samples = []
    monkeypatch.setattr(perf, '_rss', lambda: samples.append(now[0]) or int(now[0] + 1))
    recorder = perf.PerformanceRecorder(tmp_path / 'performance.json', clock=lambda: now[0])
    trainer = SimpleNamespace(device=SimpleNamespace(type='cpu'), epoch=0,
                              model=SimpleNamespace(parameters=lambda: []))
    recorder.start(trainer)
    now[0] = 1
    recorder.epoch_start(trainer)
    now[0] = 2
    recorder.batch(trainer)
    now[0] = 5
    recorder.validation(trainer)
    assert samples == [0, 1]
    now[0] = 6
    recorder.validation(trainer)
    now[0] = 7
    recorder.epoch_train_end(trainer)
    now[0] = 8
    recorder.epoch_end(trainer)
    now[0] = 9
    recorder.train_end(trainer)
    assert samples == [0, 1, 6, 7, 8, 9]
    assert recorder.data['epochs'][0]['memory']['rss_sampled_max_bytes'] == 9
    assert recorder.data['memory_overall']['rss_sampled_max_bytes'] == 10


def test_unsupported_accelerator_measurement_does_not_interrupt(tmp_path, monkeypatch):
    monkeypatch.setattr(perf, '_rss', lambda: None)
    def fail(*args): raise RuntimeError('unavailable')
    monkeypatch.setattr(perf.torch.mps, 'current_allocated_memory', fail)
    monkeypatch.setattr(perf.torch.mps, 'driver_allocated_memory', fail)
    rec = perf.PerformanceRecorder(tmp_path / 'performance.json')
    trainer = SimpleNamespace(device=SimpleNamespace(type='mps'), epoch=0,
                              model=SimpleNamespace(parameters=lambda: []))
    rec.start(trainer)
    rec.epoch_start(trainer)
    rec.epoch_train_end(trainer)
    rec.epoch_end(trainer)
    assert rec.data['epochs'][0]['memory'] == {}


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


def test_separate_memory_panels_and_no_throughput(capsys):
    from grid_detection.training_analysis import performance_report
    records = [{'epoch': 1, 'epoch_seconds': 3, 'training_seconds': 2,
                'memory': {'cuda_peak_reserved_bytes': 2 * 1024**3, 'rss_sampled_max_bytes': 1024**3}}]
    run = SimpleNamespace(history=[{'epoch': '1', 'time': '3'}], performance={'epochs': records},
                          dataset_config={'train': 100}, metadata={'training_options': {'workers': 4, 'batch': 8},
                          'resolved_workers': 0}, args={'workers': 0, 'batch': 4}, performance_warning=None)
    fig = plot_performance(run)
    assert [a.get_title() for a in fig.axes] == ['Epoch duration (callbacks)', 'Accelerator memory', 'Main-process memory']
    assert len(fig.axes[0].containers) == 2
    performance_report(run)
    out = capsys.readouterr().out
    assert 'Workers requested/native saved/effective: 4 / 0 / 0' in out
    assert 'batch requested/native: 8 / 4' in out
    assert 'throughput' not in out.lower()
    plt.close('all')


def test_summary_uses_requested_and_native_saved_settings(tmp_path, capsys):
    from grid_detection.training_analysis import summary
    run = SimpleNamespace(directory=tmp_path / 'run', dataset_root=tmp_path / 'dataset',
        metadata={'dataset_name': 'dataset', 'model_initialization': 'model.pt',
                  'training_options': {'imgsz': 1280, 'batch': 8, 'epochs': 100}},
        args={'imgsz': 640, 'batch': 4, 'epochs': 20}, performance=None,
        history=[{'epoch': '1'}], best_path=tmp_path / 'best.pt', last_path=tmp_path / 'last.pt')
    summary(run)
    output = capsys.readouterr().out
    assert 'requested image size: 1280; requested batch: 8; requested epochs: 100' in output
    assert 'Native saved arguments: image size=640, batch=4, epochs=20' in output
    assert 'best epoch: —' in output


def test_optional_artifact_write_failure_does_not_interrupt(tmp_path, monkeypatch):
    def fail(*args, **kwargs): raise OSError('read-only')
    monkeypatch.setattr(perf.os, 'replace', fail)
    with pytest.warns(RuntimeWarning, match='Could not save'):
        recorder = perf.PerformanceRecorder(tmp_path / 'performance.json')
    recorder.finish(False)
