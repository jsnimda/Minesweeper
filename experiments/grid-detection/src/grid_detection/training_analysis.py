"""Saved-run summaries and plots, independent of the analysis machine."""
import math

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def native_durations(history):
    """Differences of cumulative CSV time from Ultralytics' training-loop start."""
    previous = 0.0
    result = []
    for row in history:
        current = number(row.get('time'))
        duration = current - previous if current is not None and previous is not None else None
        result.append(duration if duration is not None and duration >= 0 else None)
        previous = current
    return result


def _axis(ax):
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    ax.set_xlabel('Epoch')
    ax.grid(alpha=.2)


def _loss_title(name):
    stem = name.removesuffix('_loss')
    return {'box': 'Box loss', 'cls': 'Classification loss', 'l1': 'L1 loss'}.get(
        stem, stem.replace('_', ' ').title() + ' loss')


def _metric_label(key):
    if key.startswith('metrics/precision'): return 'Precision'
    if key.startswith('metrics/recall'): return 'Recall'
    if key.startswith('metrics/mAP50-95'): return 'mAP50–95'
    if key.startswith('metrics/mAP50'): return 'mAP50'
    if key.startswith('lr/pg'): return 'Parameter group ' + key.removeprefix('lr/pg')
    return key


def plot_history(run):
    history = run.history
    keys = list(dict.fromkeys(k for row in history for k in row))
    losses = list(dict.fromkeys(k.split('/', 1)[1] for k in keys
                               if k.startswith(('train/', 'val/')) and 'loss' in k))
    groups = [(_loss_title(name), [f'train/{name}', f'val/{name}'], True) for name in losses]
    groups += [('Precision and recall', [k for k in keys if k.startswith(('metrics/precision', 'metrics/recall'))], False),
               ('mAP50 and mAP50–95', [k for k in keys if k.startswith(('metrics/mAP50(', 'metrics/mAP50-95('))], False),
               ('Learning rates', [k for k in keys if k.startswith('lr/')], False)]
    groups = [(title, [k for k in group if k in keys], loss) for title, group, loss in groups]
    groups = [(title, group, loss) for title, group, loss in groups if group]
    if not groups:
        print('No recognized training history metrics are available.')
        return None
    columns = 3
    rows = math.ceil(len(groups) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(15, 4 * rows), squeeze=False)
    epochs = [number(row.get('epoch')) for row in history]
    best = (run.performance or {}).get('best_epoch')
    for ax, (title, group, loss) in zip(axes.flat, groups):
        for key in group:
            values = [number(row.get(key)) for row in history]
            color = ('tab:blue' if key.startswith('train/') else 'tab:orange') if loss else None
            ax.plot(epochs, values, marker='o', markersize=3 if len(epochs) > 20 else 5,
                    label=key if loss else _metric_label(key), color=color)
        if best is not None:
            ax.axvline(best, linestyle='--', color='0.4', alpha=.65)
        ax.set_title(title)
        _axis(ax)
        if title in ('Precision and recall', 'mAP50 and mAP50–95'):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(0, 1)
        if not loss:
            ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(groups):]:
        ax.remove()
    fig.tight_layout(rect=(0, 0, 1, .94 if losses else 1))
    if losses:
        loss_axes = [axes.flat[i] for i, group in enumerate(groups) if group[2]]
        left = min(ax.get_position().x0 for ax in loss_axes[:columns])
        right = max(ax.get_position().x1 for ax in loss_axes[:columns])
        fig.legend(handles=[Line2D([], [], color='tab:blue', label='Training'),
                            Line2D([], [], color='tab:orange', label='Validation')],
                   loc='upper center', bbox_to_anchor=((left + right) / 2, 1), ncol=2)
    return fig


FIGURES = [('confusion_matrix.png', 'Confusion matrix'),
           ('confusion_matrix_normalized.png', 'Normalized confusion matrix'),
           ('BoxPR_curve.png', 'Precision–Recall curve'), ('BoxP_curve.png', 'Precision–Confidence curve'),
           ('BoxR_curve.png', 'Recall–Confidence curve'), ('BoxF1_curve.png', 'F1–Confidence curve')]


def show_validation_figures(run):
    for name, title in FIGURES:
        path = run.directory / name
        if path.is_file():
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.imshow(plt.imread(path))
            ax.set_title(title)
            ax.axis('off')
            plt.show()


def _display(value):
    return '—' if value is None else str(value)


def summary(run):
    saved, args = run.metadata, run.args
    requested = saved.get('training_options') or {}
    best = (run.performance or {}).get('best_epoch')
    print(f"Run: {run.directory.name}; dataset: {saved.get('dataset_name', run.dataset_root.name)}")
    print(f"Model initialization: {_display(saved.get('model_initialization'))}; requested image size: {_display(requested.get('imgsz'))}; requested batch: {_display(requested.get('batch'))}; requested epochs: {_display(requested.get('epochs'))}")
    print(f"Native saved arguments: image size={_display(args.get('imgsz'))}, batch={_display(args.get('batch'))}, epochs={_display(args.get('epochs'))}")
    print(f"Completed epochs: {len(run.history)}; best epoch: {_display(best)}; best checkpoint: {'available' if run.best_path.is_file() else 'missing'}; last checkpoint: {'available' if run.last_path.is_file() else 'missing'}")


MEMORY_LABELS = {
    'cuda_allocated_sampled_max_bytes': 'CUDA allocated, sampled maximum',
    'cuda_reserved_sampled_max_bytes': 'CUDA reserved, sampled maximum',
    'cuda_peak_allocated_bytes': 'CUDA allocator peak allocated (epoch window)',
    'cuda_peak_reserved_bytes': 'CUDA allocator peak reserved (epoch window)',
    'mps_allocated_sampled_max_bytes': 'MPS tensor allocation, sampled maximum',
    'mps_driver_sampled_max_bytes': 'MPS driver allocation, sampled maximum',
    'rss_sampled_max_bytes': 'Main-process RSS, sampled maximum',
}


def performance_report(run):
    saved, args, perf = run.metadata, run.args, run.performance or {}
    requested = saved.get('training_options') or {}
    versions = saved.get('versions') or {}
    print(f"Python {_display(versions.get('python'))} | PyTorch {_display(versions.get('pytorch'))} | Ultralytics {_display(versions.get('ultralytics'))}")
    print(f"Device requested/effective: {_display(saved.get('device_requested'))} / {_display(saved.get('resolved_device'))}; AMP requested/effective: {_display(saved.get('amp_requested'))} / {_display(saved.get('resolved_amp'))}")
    print(f"Workers requested/native saved/effective: {_display(requested.get('workers'))} / {_display(args.get('workers'))} / {_display(saved.get('resolved_workers'))}")
    print(f"Image size requested/native: {_display(requested.get('imgsz'))} / {_display(args.get('imgsz'))}; batch requested/native: {_display(requested.get('batch'))} / {_display(args.get('batch'))}; native cumulative time: {_display(run.history[-1].get('time'))} s")
    print(f"Invocation time: {_display(perf.get('invocation_seconds'))} s; unfused training model parameters: {_display(perf.get('model_parameters'))}")
    if run.performance_warning:
        print(f"Performance observations: {run.performance_warning}")
    if not perf.get('epochs'):
        print('Training-phase duration and memory observations are unavailable.')
    for key, value in (perf.get('memory_overall') or {}).items():
        if value is None:
            continue
        label = MEMORY_LABELS.get(key, key.replace('_', ' '))
        if key.startswith('cuda_peak_'):
            label += ', maximum across measured epoch windows'
        print(f"{label}: {value / 1024**3:.2f} GiB")


def plot_performance(run):
    perf = run.performance or {}
    records = perf.get('epochs', [])
    observed = [r for r in records if r.get('epoch_seconds') is not None or r.get('training_seconds') is not None]
    panels = []
    if observed:
        panels.append(('duration', observed))
    else:
        native = [(number(row.get('epoch')), value) for row, value in zip(run.history, native_durations(run.history))
                  if number(row.get('epoch')) is not None and value is not None]
        if native: panels.append(('native', native))
    keys = {key for r in records for key, value in (r.get('memory') or {}).items() if value is not None}
    accelerator_keys = [k for k in MEMORY_LABELS if k in keys and k != 'rss_sampled_max_bytes']
    if accelerator_keys: panels.append(('accelerator', accelerator_keys))
    if 'rss_sampled_max_bytes' in keys: panels.append(('rss', ['rss_sampled_max_bytes']))
    if not panels:
        print('No epoch performance measurements available.')
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), squeeze=False)
    for ax, (kind, data) in zip(axes.flat, panels):
        if kind == 'native':
            ax.bar([v[0] for v in data], [v[1] for v in data], label='Native CSV differences')
            ax.set_title('Epoch duration (native CSV)')
            ax.set_ylabel('Seconds')
        elif kind == 'duration':
            for offset, key, label in [(-.18, 'epoch_seconds', 'Epoch: start to fit end'),
                                       (.18, 'training_seconds', 'Training: start to train end')]:
                available = [(r['epoch'], r[key]) for r in data if r.get(key) is not None]
                if available:
                    ax.bar([x + offset for x, _ in available], [y for _, y in available], width=.36, label=label)
            ax.set_title('Epoch duration (callbacks)')
            ax.set_ylabel('Seconds')
        else:
            for key in data:
                available = [(r['epoch'], r['memory'][key] / 1024**3) for r in records
                             if (r.get('memory') or {}).get(key) is not None]
                ax.plot([x for x, _ in available], [y for _, y in available], marker='o', markersize=4,
                        label=MEMORY_LABELS[key])
            ax.set_title('Accelerator memory' if kind == 'accelerator' else 'Main-process memory')
            ax.set_ylabel('GiB')
        _axis(ax)
        ax.legend(fontsize=7)
    fig.tight_layout()
    return fig
