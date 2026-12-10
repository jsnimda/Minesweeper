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
    ("Critical occupancy IoU", "critical_iou"),
    ("Noncritical occupancy IoU", "noncritical_iou"),
    ("Whole occupancy IoU", "iou"),
    ("Critical occupancy BCE", "critical_bce_mean"),
    ("Noncritical occupancy BCE", "noncritical_bce_mean"),
    ("Balanced occupancy BCE", "occupancy_balanced_bce"),
    ("Boundary precision", "boundary_precision"),
    ("Boundary recall", "boundary_recall"),
    ("Boundary IoU", "boundary_iou"),
    ("Boundary F1", "boundary_f1"),
    ("Phase quality", "phase_quality"),
    ("Geometry fitness", "fitness"),
)


def metric_value(row, split, key):
    """Get a target metric, converting phase errors to percentage of pitch."""
    if row is None:
        return None
    metrics = row.get(split, {}).get("metrics", {}).get("all", {})
    if key.startswith(("critical_", "noncritical_")):
        region, statistic = key.split("_", 1)
        value = (metrics.get("occupancy_regions", {}).get(region) or {}).get(statistic)
    else:
        value = metrics.get(key)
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
        ("Occupancy objective", run.config.get("occupancy_objective", "masked_bce")),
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
    performance = getattr(run, "performance", None) or {}
    epochs = performance.get("epochs", [])
    sessions = performance.get("invocations", [])
    invocation_seconds = [item["seconds"] for item in sessions if item.get("seconds") is not None]
    complete_seconds = [item.get("complete_epoch_seconds") for item in epochs]
    show_table("Saved execution and completed epochs", ("Field", "Value"), [
        ("Python", environment.get("python")),
        ("PyTorch", environment.get("torch")),
        ("Platform", environment.get("platform")),
        ("Requested / effective device", (run.outcomes.get("device_requested"), run.outcomes.get("device_effective"))),
        ("Requested / effective AMP", (run.outcomes.get("amp_requested"), run.outcomes.get("amp_effective"))),
        ("Completed epochs", len(run.history)),
        ("Recorded invocation seconds (recorded sessions only)", _complete_sum(invocation_seconds)),
        ("Invocation coverage", f"{len(invocation_seconds)} / {len(sessions)} recorded sessions; historical sessions may be unavailable"),
        ("Completed epoch seconds", totals["epoch_seconds"]),
        ("Complete epoch seconds (measured epochs only)", _complete_sum(complete_seconds)),
        ("Complete epoch timing coverage", f"{len(epochs)} / {len(run.history)} epochs"),
        ("Processed train / validation samples", (totals["samples"]["train"], totals["samples"]["validation"])),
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


OPERATION_LABELS = {
    "retrieval": "Batch retrieval",
    "preprocessing": "Preprocessing and transfer",
    "forward_loss": "Forward and loss",
    "backward": "Backward",
    "optimizer": "Optimizer operations",
    "metrics": "Metrics",
    "other": "Other split overhead",
}


def operation_rows(performance, split):
    """Summarize measured epochs only; means use batch or optimizer-attempt counts."""
    epochs = (performance or {}).get("epochs", [])
    measured = [row[split] for row in epochs if isinstance(row.get(split), dict)]
    denominator = sum(row["seconds"] for row in measured)
    rows = []
    for key, label in OPERATION_LABELS.items():
        if not any(key in row["durations"] for row in measured):
            continue
        duration = sum(row["durations"].get(key, 0.0) for row in measured)
        count = sum(row["counts"].get(key, 0) for row in measured)
        rows.append((label, duration, 100 * duration / denominator if denominator else None,
                     duration / count if count else None, count if count else None))
    return rows, len(measured)


def detailed_epoch_components(row):
    """Return exclusive components referenced to complete epoch wall time."""
    train = row.get("train")
    validation = row.get("validation")
    if not isinstance(train, dict) or not isinstance(validation, dict):
        return None
    durations = train["durations"]
    components = {label: durations.get(key, 0.0) for key, label in OPERATION_LABELS.items() if key != "other"}
    components["Validation"] = validation["seconds"]
    components["Checkpoint and artifacts"] = sum(row.get(key) or 0.0 for key in (
        "checkpoint_state_seconds", "last_checkpoint_seconds", "best_checkpoint_seconds",
        "history_seconds", "summary_seconds",
    ))
    components["Other overhead"] = max(0.0, row["complete_epoch_seconds"] - sum(components.values()))
    return components


def show_invocation_breakdown(run):
    sessions = (getattr(run, "performance", None) or {}).get("invocations", [])
    rows = []
    for index, session in enumerate(sessions, 1):
        total = session.get("seconds")
        for key, value in (session.get("breakdown") or {}).items():
            rows.append((index, session.get("status"), session.get("scope"), key.replace("_", " "),
                         value, 100 * value / total if total else None))
    show_table("Invocation host wall time (each session has its own denominator)",
               ("Session", "Status", "Scope", "Component", "Seconds", "%"), rows)
    if not rows:
        print("Detailed invocation timing unavailable.")


def show_operation_breakdown(run):
    performance = getattr(run, "performance", None)
    for split in ("train", "validation"):
        rows, covered = operation_rows(performance, split)
        print(f"{split.title()} operation coverage: {covered} of {len(run.history)} completed epochs.")
        if rows:
            show_table(f"{split.title()} host wall time for measured epochs",
                       ("Operation", "Seconds", "% of split", "Seconds / attempt", "Attempts"), rows)
