"""Plots of saved training target metrics and performance."""
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from .analysis import metric_value


def _finish_axis(axis, best_epoch=None):
    axis.set_xlabel("Epoch")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    if axis.lines and best_epoch is not None:
        axis.axvline(best_epoch, color="black", linestyle=":", label=f"Best epoch {best_epoch}")
    if axis.lines:
        axis.legend(fontsize=8)
    else:
        axis.text(0.5, 0.5, "Unavailable", ha="center", transform=axis.transAxes)


def plot_history(history, best_epoch=None):
    """Plot recorded target metrics; angular errors are percentages of pitch."""
    panels = (
        ("Total loss", ("loss",)),
        ("Phase loss", ("phase_loss",)),
        ("Occupancy loss", ("occupancy_loss",)),
        ("Boundary loss", ("boundary_loss",)),
        ("Phase angular error (% pitch)", ("phase_mae_radians_x", "phase_mae_radians_y")),
        ("Occupancy IoU", ("critical_iou", "noncritical_iou", "iou")),
        ("Boundary metrics", ("boundary_precision", "boundary_recall", "boundary_iou", "boundary_f1")),
        ("Geometry fitness", ("fitness", "phase_quality")),
    )
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), constrained_layout=True)
    for axis, (title, keys) in zip(axes.flat, panels):
        for split in ("train", "validation"):
            for key in keys:
                values = [metric_value(row, split, key) for row in history]
                if any(value is not None for value in values):
                    label = split if len(keys) == 1 else f"{split} {key.replace('phase_mae_radians_', '').replace('boundary_', '')}"
                    axis.plot([row["epoch"] for row in history],
                              [value if value is not None else float("nan") for value in values],
                              marker="o", markersize=3, label=label)
        axis.set_title(title)
        _finish_axis(axis, best_epoch)
    axis = axes.flat[-1]
    values = [row.get("learning_rate") for row in history]
    if any(value is not None for value in values):
        axis.plot([row["epoch"] for row in history],
                  [value if value is not None else float("nan") for value in values],
                  marker="o", markersize=3, label="Learning rate")
    axis.set_title("Learning rate")
    _finish_axis(axis, best_epoch)
    return fig


def plot_throughput(history):
    """Plot the recorded per-epoch split throughput."""
    fig, axis = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    for split in ("train", "validation"):
        values = [row.get(split, {}).get("samples_per_second") for row in history]
        if any(value is not None for value in values):
            axis.plot([row["epoch"] for row in history],
                      [value if value is not None else float("nan") for value in values],
                      marker="o", markersize=3, label=split)
    axis.set(title="Recorded throughput", ylabel="Samples / second")
    _finish_axis(axis)
    return fig


def plot_invocation_breakdown(performance):
    """Plot exclusive components separately for each recorded invocation."""
    sessions = (performance or {}).get("invocations", [])
    keys = list(dict.fromkeys(key for session in sessions for key in (session.get("breakdown") or {})))
    fig, axis = plt.subplots(figsize=(10, max(2.5, len(sessions) * 0.6 + 1)), constrained_layout=True)
    left = [0.0] * len(sessions)
    for key in keys:
        values = [(session.get("breakdown") or {}).get(key, 0.0) for session in sessions]
        axis.barh(range(len(sessions)), values, left=left, label=key.replace("_", " "))
        left = [a + b for a, b in zip(left, values)]
    axis.set_yticks(range(len(sessions)), [f"{i + 1}: {s.get('status', 'unknown')}" for i, s in enumerate(sessions)])
    axis.set(xlabel="Host wall seconds", title="Recorded invocation breakdown")
    if keys:
        axis.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    else:
        axis.text(0.5, 0.5, "Unavailable", ha="center", transform=axis.transAxes)
    return fig


def plot_epoch_breakdown(run):
    """Plot detailed complete epochs, retaining coarse historical epoch bars."""
    from .analysis import detailed_epoch_components

    detailed = {row["epoch"]: detailed_epoch_components(row)
                for row in (getattr(run, "performance", None) or {}).get("epochs", [])}
    components = []
    for row in run.history:
        values = detailed.get(row["epoch"])
        if values is None:
            train = row.get("train", {}).get("seconds")
            validation = row.get("validation", {}).get("seconds")
            epoch = row.get("performance", {}).get("epoch_seconds")
            values = ({"Training (coarse)": train, "Validation": validation,
                       "Other overhead (coarse)": max(0.0, epoch - train - validation)}
                      if all(isinstance(value, (int, float)) for value in (train, validation, epoch)) else {})
        components.append(values)
    keys = list(dict.fromkeys(key for values in components for key in values))
    fig, axis = plt.subplots(figsize=(10, 4), constrained_layout=True)
    bottom = [0.0] * len(components)
    for key in keys:
        values = [item.get(key, 0.0) for item in components]
        axis.bar([row["epoch"] for row in run.history], values, bottom=bottom, label=key)
        bottom = [a + b for a, b in zip(bottom, values)]
    axis.set(xlabel="Epoch", ylabel="Host wall seconds", title="Epoch duration (historical bars exclude artifacts)")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    if keys:
        axis.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    else:
        axis.text(0.5, 0.5, "Unavailable", ha="center", transform=axis.transAxes)
    return fig
