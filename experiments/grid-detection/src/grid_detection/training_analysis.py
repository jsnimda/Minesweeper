"""Saved-run summaries and plots, independent of the analysis machine."""
import math
import statistics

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
            ax.axvline(best, linestyle='--', color='0.4', alpha=.65, label=f'Best epoch: {best} (best checkpoint)')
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
        handles = [Line2D([], [], color='tab:blue', label='Training'),
                   Line2D([], [], color='tab:orange', label='Validation')]
        if best is not None:
            handles.append(Line2D([], [], color='0.4', linestyle='--', label=f'Best epoch: {best} (best checkpoint)'))
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=((left + right) / 2, 1), ncol=len(handles))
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
    versions = saved.get('versions') or {}
    print(f"Resolved device: {_display(saved.get('resolved_device'))}; AMP: {_display(saved.get('resolved_amp'))}; workers: {_display(saved.get('resolved_workers'))}; model parameters: {_display((run.performance or {}).get('model_parameters'))}")
    print(f"Saved versions: PyTorch {_display(versions.get('pytorch'))}; Ultralytics {_display(versions.get('ultralytics'))}")
    print(f"Completed epochs: {len(run.history)}; best epoch: {_display(best)}; best checkpoint: {'available' if run.best_path.is_file() else 'missing'}; last checkpoint: {'available' if run.last_path.is_file() else 'missing'}")


# Colors are shared by invocation and epoch plots where phases correspond.
PHASES = {
    'dataset_preparation': ('Dataset preparation', '#9467bd'),
    'yolo_initialization': ('YOLO initialization', '#e377c2'),
    'trainer_setup': ('Trainer setup', '#17becf'),
    'epoch_training': ('Training phase', '#1f77b4'),
    'loader_wait_seconds': ('Batch retrieval wait', '#17becf'),
    'preprocess_seconds': ('Preprocessing', '#9467bd'),
    'batch_work_seconds': ('Remaining batch work', '#1f77b4'),
    'optimizer_seconds': ('Optimizer steps', '#8c564b'),
    'epoch_validation': ('Validation', '#ff7f0e'),
    'epoch_checkpoint': ('Checkpoint saving', '#2ca02c'),
    'epoch_other': ('Other epoch overhead', '#7f7f7f'),
    'final_evaluation_cleanup': ('Final evaluation and cleanup', '#bcbd22'),
    'other_invocation': ('Other invocation overhead', '#4d4d4d'),
}


def _rate(images, seconds):
    return images / seconds if images is not None and seconds is not None and seconds > 0 else None


def performance_values(run):
    """Compute aggregate rates from matched completed epochs, never from mean rates."""
    perf = run.performance or {}
    records = perf.get('epochs', [])
    counts = [r.get('processed_images') for r in records]
    images = sum(counts) if counts and all(type(n) is int and n >= 0 for n in counts) else None
    durations = [number(r.get('epoch_seconds')) for r in records]
    valid_durations = [v for v in durations if v is not None and v >= 0]
    train = [number(r.get('training_seconds')) for r in records]
    train_total = sum(train) if train and all(v is not None and v >= 0 for v in train) else None
    epoch_total = sum(durations) if durations and all(v is not None and v >= 0 for v in durations) else None
    return {'records': records, 'images': images,
            'mean_epoch': statistics.mean(valid_durations) if valid_durations else None,
            'median_epoch': statistics.median(valid_durations) if valid_durations else None,
            'training_rate': _rate(images, train_total), 'epoch_rate': _rate(images, epoch_total),
            'invocation_rate': _rate(images, number(perf.get('invocation_seconds')))}


def _fmt(value, unit=''):
    return 'unavailable' if value is None else f'{value:.2f}{unit}'


def performance_report(run):
    perf = run.performance or {}
    values = performance_values(run)
    count = len(values['records'])
    print('All durations are host wall-clock observations; accelerator execution can be asynchronous.')
    print(f"Invocation: {_fmt(number(perf.get('invocation_seconds')), ' s')}; training call: {_fmt(number(perf.get('training_call_seconds')), ' s')}; status: {_display(perf.get('status'))}")
    print(f"Completed epochs: {len(run.history)} in saved history; {count} with timing records.")
    print(f"Processed images in recorded completed epochs: {_display(values['images'])} (actual counts; unavailable when any count is missing).")
    measured_epochs = sum(number(r.get('epoch_seconds')) is not None for r in values['records'])
    print(f"Epoch duration mean / median: {_fmt(values['mean_epoch'], ' s')} / {_fmt(values['median_epoch'], ' s')} ({measured_epochs} recorded durations).")
    print(f"Aggregate training-phase throughput: {_fmt(values['training_rate'], ' images/s')}; effective epoch throughput: {_fmt(values['epoch_rate'], ' images/s')}.")
    print(f"Overall effective throughput: {_fmt(values['invocation_rate'], ' images/s')} (completed-epoch images / invocation time).")
    if perf.get('status') == 'partial':
        print('Partial run: unfinished or retried work is excluded from completed-epoch image counts.')
    if run.performance_warning:
        print(f'Performance observations: {run.performance_warning}')


def plot_invocation_breakdown(run):
    perf = run.performance or {}
    total = number(perf.get('invocation_seconds'))
    phases = perf.get('invocation_phases') or {}
    if total is None or total <= 0 or not phases:
        print('Invocation breakdown unavailable.')
        return None
    print(f"{'Phase':34} {'Seconds':>10} {'%':>8}")
    fig, ax = plt.subplots(figsize=(13, 4))
    left = 0.0
    for key in ('dataset_preparation', 'yolo_initialization', 'trainer_setup', 'epoch_training',
                'epoch_validation', 'epoch_checkpoint', 'epoch_other', 'final_evaluation_cleanup', 'other_invocation'):
        label, color = PHASES[key]
        value = number(phases.get(key))
        if value is None:
            print(f'{label:34} {"unavailable":>10} {"—":>8}')
            continue
        print(f'{label:34} {value:10.2f} {100 * value / total:7.1f}%')
        if value > 0:
            ax.barh([0], [value], left=left, color=color, label=label)
            left += value
    if any(phases.get(key) is None for key in ('epoch_training', 'epoch_validation', 'epoch_checkpoint', 'epoch_other')):
        print('Unavailable phase time is included in other invocation overhead.')
    ax.set_xlabel('Host wall time (seconds)')
    ax.set_yticks([])
    ax.set_xlim(0, total)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8, borderaxespad=0)
    fig.subplots_adjust(right=.72)
    return fig


def _epoch_parts(record):
    detail = ('loader_wait_seconds', 'preprocess_seconds', 'batch_work_seconds', 'optimizer_seconds')
    values = [number(record.get(k)) for k in detail]
    other_training = number(record.get('other_training_seconds'))
    validation = number(record.get('validation_seconds'))
    checkpoint = number(record.get('checkpoint_seconds'))
    overhead = number(record.get('other_seconds'))
    if all(v is not None for v in (*values, other_training, validation, checkpoint, overhead)):
        return dict(zip((*detail, 'epoch_validation', 'epoch_checkpoint', 'epoch_other'),
                        (*values, validation, checkpoint, other_training + overhead)))
    training = number(record.get('training_seconds'))
    if all(v is not None for v in (training, validation, checkpoint, overhead)):
        return {'epoch_training': training, 'epoch_validation': validation,
                'epoch_checkpoint': checkpoint, 'epoch_other': overhead}
    return None


def print_epoch_phase_summary(records):
    """Aggregate only complete, comparable phase breakdowns and observed counts."""
    parts = [_epoch_parts(record) for record in records]
    durations = [number(record.get('epoch_seconds')) for record in records]
    if not records or any(p is None for p in parts) or any(d is None for d in durations):
        print('Aggregate epoch phase table unavailable: some epoch components or durations are missing.')
        return
    if any(set(p) != set(parts[0]) for p in parts):
        print('Aggregate epoch phase table unavailable: detailed and coarse epoch observations are mixed.')
        return
    total = sum(durations)
    if total <= 0:
        print('Aggregate epoch phase table unavailable: completed epoch time is zero.')
        return
    print(f"{'Epoch phase':27} {'Total (s)':>10} {'Epoch %':>8} {'Mean (s)':>20}")
    for key in parts[0]:
        seconds = sum(p[key] for p in parts)
        count_key = ('completed_batches' if key in ('loader_wait_seconds', 'preprocess_seconds', 'batch_work_seconds')
                     else 'optimizer_steps' if key == 'optimizer_seconds' else None)
        counts = [record.get(count_key) for record in records] if count_key else []
        if counts and all(type(value) is int and value >= 0 for value in counts) and sum(counts) > 0:
            unit = 'batch' if count_key == 'completed_batches' else 'step'
            mean = f'{seconds / sum(counts):.4f} / {unit}'
        else:
            mean = '—'
        print(f"{PHASES[key][0]:27} {seconds:10.2f} {100 * seconds / total:7.1f}% {mean:>20}")
    print(f"{'Completed epoch time':27} {total:10.2f} {100:7.1f}%")


def plot_epoch_breakdown(run):
    records = (run.performance or {}).get('epochs', [])
    if not records:
        print('Aggregate epoch phase table unavailable: no saved phase observations.')
        native = [(number(row.get('epoch')), seconds) for row, seconds in
                  zip(run.history, native_durations(run.history))
                  if number(row.get('epoch')) is not None and seconds is not None]
        if not native:
            print('Epoch breakdown unavailable.')
            return None
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.bar([epoch for epoch, _ in native], [seconds for _, seconds in native],
               color='#d9d9d9', label='Native CSV differences (components unavailable)')
        _axis(ax)
        ax.set_ylabel('Host wall time (seconds)')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8, borderaxespad=0)
        fig.subplots_adjust(right=.72)
        return fig
    print_epoch_phase_summary(records)
    fig, ax = plt.subplots(figsize=(13, 4))
    used = set()
    for record in records:
        epoch = record['epoch']
        parts = _epoch_parts(record)
        if parts is None:
            duration = number(record.get('epoch_seconds'))
            if duration is not None:
                label = 'Epoch total (components unavailable)'
                ax.bar(epoch, duration, color='#d9d9d9', label=label if label not in used else None)
                used.add(label)
            continue
        bottom = 0.0
        for key, value in parts.items():
            label, color = PHASES[key]
            ax.bar(epoch, value, bottom=bottom, color=color, label=label if label not in used else None)
            used.add(label)
            bottom += value
    best = (run.performance or {}).get('best_epoch')
    if best is not None:
        ax.axvline(best, linestyle='--', color='black', alpha=.55, label=f'Best epoch: {best} (best checkpoint)')
    _axis(ax)
    ax.set_ylabel('Host wall time (seconds)')
    if used or best is not None:
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8, borderaxespad=0)
    fig.subplots_adjust(right=.72)
    return fig


def plot_throughput(run):
    records = (run.performance or {}).get('epochs', [])
    if not records or not any(r.get('processed_images') is not None for r in records):
        print('Actual per-epoch throughput unavailable; image counts were not recorded.')
        return None
    fig, ax = plt.subplots(figsize=(10, 4))
    epochs = [r['epoch'] for r in records]
    for key, label in (('training_seconds', 'Training phase'), ('epoch_seconds', 'Complete epoch')):
        rates = [_rate(r.get('processed_images'), number(r.get(key))) for r in records]
        ax.plot(epochs, rates, marker='.', label=label)
    best = (run.performance or {}).get('best_epoch')
    if best is not None:
        ax.axvline(best, linestyle='--', color='black', alpha=.55, label=f'Best epoch: {best} (best checkpoint)')
    _axis(ax)
    ax.set_ylabel('Actual images / host wall second')
    ax.legend()
    fig.tight_layout()
    return fig
