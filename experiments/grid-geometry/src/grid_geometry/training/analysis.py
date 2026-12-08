"""Reports and calculations for saved geometry training runs."""
import math

from grid_geometry.notebook_display import show_table


METRICS = (
    ("Total loss", "loss"),
    ("Phase loss", "phase_loss"),
    ("Occupancy loss", "occupancy_loss"),
    ("Boundary loss", "boundary_loss"),
    ("Phase X error (% pitch)", "phase_mae_radians_x"),
    ("Phase Y error (% pitch)", "phase_mae_radians_y"),
    ("Occupancy IoU", "iou"),
    ("Boundary precision", "boundary_precision"),
    ("Boundary recall", "boundary_recall"),
)


def metric_value(row, split, key):
    """Get a target metric, converting phase errors to percentage of pitch."""
    if row is None:
        return None
    value = row.get(split, {}).get("metrics", {}).get("all", {}).get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return None
    if key in ("phase_mae_radians_x", "phase_mae_radians_y"):
        return value * 100 / (2 * math.pi)
    return value


def selected_epochs(history, best_epoch):
    """Select the recorded best and final rows without substituting missing data."""
    best = next((row for row in history if row.get("epoch") == best_epoch), None) if best_epoch is not None else None
    return best, history[-1] if history else None


def history_rows(history, best_epoch):
    best, final = selected_epochs(history, best_epoch)
    return [
        (label, metric_value(best, "train", key), metric_value(best, "validation", key),
         metric_value(final, "train", key), metric_value(final, "validation", key))
        for label, key in METRICS
    ]


def side_rows(history, best_epoch):
    best, final = selected_epochs(history, best_epoch)

    def side_value(row, split, side, metric):
        if row is None:
            return None
        value = (row.get(split, {}).get("metrics", {}).get("all", {})
                 .get("boundary_sides", {}).get(side, {}).get(metric))
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None

    return [
        (side.title(), split, metric.title(), side_value(best, split, side, metric),
         side_value(final, split, side, metric))
        for side in ("left", "right", "top", "bottom")
        for split in ("train", "validation")
        for metric in ("precision", "recall")
    ]


def show_history_summary(run):
    best, final = selected_epochs(run.history, run.outcomes.get("best_epoch"))
    show_table("Target metrics: best and final epochs", ("Metric", "Best train", "Best validation", "Final train", "Final validation"),
               history_rows(run.history, run.outcomes.get("best_epoch")))
    print(f"Best epoch: {best.get('epoch') if best else 'unavailable'}; final epoch: {final.get('epoch') if final else 'unavailable'}")
    show_table("Boundary target metrics by side", ("Side", "Split", "Metric", "Best", "Final"),
               side_rows(run.history, run.outcomes.get("best_epoch")))


def _complete_sum(values):
    if not values or any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) for value in values):
        return None
    return sum(values)


def performance_totals(history):
    """Aggregate recorded intervals; do not estimate missing epochs or rates."""
    epoch = _complete_sum([row.get("performance", {}).get("epoch_seconds") for row in history])
    seconds = {
        split: _complete_sum([row.get(split, {}).get("seconds") for row in history])
        for split in ("train", "validation")
    }
    samples = {
        split: _complete_sum([row.get(split, {}).get("samples") for row in history])
        for split in ("train", "validation")
    }
    rates = {
        split: samples[split] / seconds[split] if samples[split] is not None and seconds[split] is not None and seconds[split] > 0 else None
        for split in ("train", "validation")
    }
    overhead = epoch - seconds["train"] - seconds["validation"] if epoch is not None and all(value is not None for value in seconds.values()) else None
    return {
        "epoch_seconds": epoch,
        "split_seconds": seconds,
        "samples": samples,
        "samples_per_second": rates,
        "other_epoch_overhead_seconds": overhead,
        "successful_updates": _complete_sum([row.get("train", {}).get("successful_updates") for row in history]),
        "skipped_updates": _complete_sum([row.get("train", {}).get("skipped_updates") for row in history]),
    }


def show_run_summary(run):
    dataset = run.dataset_config
    state = run.state
    outcomes = run.outcomes
    show_table("Saved run and dataset", ("Field", "Value"), [
        ("Run directory", run.directory),
        ("Last checkpoint", run.last_path),
        ("Best checkpoint", run.best_path),
        ("Architecture", state.get("model_id")),
        ("Resolved architecture parameters", state.get("architecture_parameters")),
        ("Representation", state.get("representation_id")),
        ("Dataset directory", run.dataset_root),
        ("Dataset identity", state.get("dataset_identity")),
        ("Dataset revision", dataset.get("generator_revision")),
        ("Dataset configuration fingerprint", dataset.get("config_sha256")),
        ("Input dimensions", dataset.get("input_size")),
        ("Split counts (train / val / test)", tuple(dataset.get(split) for split in ("train", "val", "test"))),
        ("Requested / effective device", (outcomes.get("device_requested"), outcomes.get("device_effective"))),
        ("Requested / effective AMP", (outcomes.get("amp_requested"), outcomes.get("amp_effective"))),
        ("Completed / best epoch", (outcomes.get("completed_epochs"), outcomes.get("best_epoch"))),
        ("Selection metric / best value", (run.config.get("selection_metric"), outcomes.get("best_value"))),
        ("Stopping reason", outcomes.get("stopping_reason")),
    ])
    show_table("Saved training configuration", ("Setting", "Value"),
               [(key, value) for key, value in run.config.items() if key not in ("dataset_root", "output_dir", "architecture", "architecture_parameters")])


def show_performance_summary(run):
    environment = run.state.get("environment") or {}
    totals = performance_totals(run.history)
    show_table("Saved execution and completed epochs", ("Field", "Value"), [
        ("Python", environment.get("python")),
        ("PyTorch", environment.get("torch")),
        ("Platform", environment.get("platform")),
        ("Requested / effective device", (run.outcomes.get("device_requested"), run.outcomes.get("device_effective"))),
        ("Requested / effective AMP", (run.outcomes.get("amp_requested"), run.outcomes.get("amp_effective"))),
        ("Completed epoch seconds", totals["epoch_seconds"]),
        ("Train samples / second", totals["samples_per_second"]["train"]),
        ("Validation samples / second", totals["samples_per_second"]["validation"]),
        ("Successful optimizer updates", totals["successful_updates"]),
        ("Skipped optimizer updates", totals["skipped_updates"]),
    ])


def show_epoch_breakdown(run):
    totals = performance_totals(run.history)
    show_table("Completed-epoch host wall time", ("Interval", "Seconds"), [
        ("Training split", totals["split_seconds"]["train"]),
        ("Validation split", totals["split_seconds"]["validation"]),
        ("Other epoch overhead", totals["other_epoch_overhead_seconds"]),
        ("Total completed epochs", totals["epoch_seconds"]),
    ])


def show_device_memory(run):
    memory = run.state.get("device_memory") or {}
    show_table("CUDA allocator memory at last recorded checkpoint (MiB)", ("Measurement", "MiB"), [
        (label, memory[key] / 2**20 if memory.get(key) is not None else None)
        for label, key in (
            ("Allocated", "allocated_bytes"),
            ("Reserved", "reserved_bytes"),
            ("Peak allocated", "peak_allocated_bytes"),
            ("Peak reserved", "peak_reserved_bytes"),
        )
    ])
