"""Persist configured runs at completed epoch boundaries."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import pickle
import random
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from .checkpoints import (CHECKPOINT_VERSION, REFERENCE_EXTRACTOR, TORCH_EXTRACTOR,
                          _save_checkpoint, _write_json, read_checkpoint)
from .config import ACCURACY_SELECTION_METRIC, DUAL_SELECTION_METRIC, TrainingConfig
from .data import NativeBoardDataset, TorchBoardDataset, make_board_loader
from .dataset import BoardDataset
from .dataset.schema import label_contract
from .metrics import BoardMetrics
from .models import create_model
from .models.architecture import ADAPTIVE_SURFACE_PROTO_ARCHITECTURE
from .training import EpochMetrics, iter_fit_epochs, make_optimizer, seed_training, select_device


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _dataset_identity(train: BoardDataset, validation: BoardDataset) -> dict:
    """Record manifest provenance and file inventory, without decoding images."""
    manifest = train.manifest
    if validation.manifest != manifest:
        raise ValueError("Dataset manifest changed while opening the training and validation splits")
    inventory = sha256()
    splits = {}
    for source in (train, validation):
        splits[source.split] = len(source)
        for sample_id in source.sample_ids:
            for name in ("annotation.json", "image.png"):
                relative = Path(source.split) / sample_id / name
                stat = (source.root / relative).stat()
                inventory.update(_json_bytes([relative.as_posix(), stat.st_size, stat.st_mtime_ns]))
    return {
        "config_sha256": manifest["config_sha256"],
        "manifest_sha256": sha256(_json_bytes(manifest)).hexdigest(),
        "inventory_sha256": inventory.hexdigest(),
        "schema_version": manifest["schema_version"],
        "dataset_name": manifest["dataset_name"],
        "evaluation_policy": manifest["evaluation_policy"],
        "provenance": manifest["provenance"],
        "split_counts": splits,
    }


def _board_summary(metrics: BoardMetrics) -> dict:
    return {
        **asdict(metrics), "cell_accuracy": metrics.cell_accuracy,
        "exact_board_accuracy": metrics.exact_board_accuracy, "incomplete_boards": metrics.incomplete_boards,
    }


def _epoch_summary(metrics: EpochMetrics) -> dict:
    classification = asdict(metrics.classification)
    classification["hidden_as_empty"]["rate"] = metrics.classification.hidden_as_empty.rate
    classification["empty_as_hidden"]["rate"] = metrics.classification.empty_as_hidden.rate
    summary = {
        "loss_sum": metrics.loss_sum, "mean_loss": metrics.mean_loss, "visible_nll": metrics.visible_nll,
        "supervised_cells": metrics.supervised_cells, "num_boards": metrics.num_boards,
        "num_batches": metrics.num_batches, "optimizer_updates": metrics.optimizer_updates,
        "last_step_loss": metrics.last_step_loss, "classification": classification,
        "board_metrics": _board_summary(metrics.board_metrics),
        "strata": {name: {key: _board_summary(group) for key, group in groups.items()}
                   for name, groups in metrics.strata.items()},
    }
    if metrics.dual is not None:
        summary["dual"] = asdict(metrics.dual)
    if metrics.prototype is not None:
        summary["classification_mean_loss"] = metrics.dual.combined_objective
        summary["prototype"] = metrics.prototype
    return summary


def _selection_value(validation: dict, metric: str) -> float:
    """The visible accuracy is cell-weighted over extraction-valid slots."""
    if metric == ACCURACY_SELECTION_METRIC:
        value = validation["classification"]["accuracy"]
    else:
        value = validation["visible_nll" if metric == DUAL_SELECTION_METRIC else "mean_loss"]
    if (type(value) not in (int, float) or not math.isfinite(value)
            or (metric == ACCURACY_SELECTION_METRIC and not 0 <= value <= 1)):
        raise ValueError("Invalid validation selection metric")
    return value


def _rng_snapshot(device: torch.device, train: DataLoader, validation: DataLoader) -> dict:
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    accelerator = None
    if device.type == "cuda":
        accelerator = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        accelerator = torch.mps.get_rng_state(device)
    return {
        "python": random.getstate(),
        "numpy": [algorithm, keys.tolist(), int(position), int(has_gauss), float(cached)],
        "torch_cpu": torch.get_rng_state(),
        "accelerator_type": device.type,
        "accelerator": accelerator,
        "train_loader": train.generator.get_state(),
        "validation_loader": validation.generator.get_state(),
    }


def _restore_rng(state: dict, device: torch.device, train: DataLoader, validation: DataLoader) -> None:
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch_cpu"])
    if state["accelerator_type"] == device.type:
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["accelerator"], device)
        elif device.type == "mps":
            torch.mps.set_rng_state(state["accelerator"], device)
    train.generator.set_state(state["train_loader"])
    validation.generator.set_state(state["validation_loader"])


def _cpu_weights(model: nn.Module) -> dict:
    return {key: value.detach().to(device="cpu", copy=True) for key, value in model.state_dict().items()}


def _check_resume(state: dict, config: TrainingConfig, dataset: dict) -> None:
    if state.get("kind") != "last" or not all(
        key in state for key in ("optimizer_state", "best_model_state", "best_config", "rng_state")
    ):
        raise ValueError("Resume requires the full last.pt checkpoint")
    if not isinstance(state.get("run_id"), str) or not state["run_id"]:
        raise ValueError("Checkpoint is missing its run identity")
    if (config.architecture == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE
            and state.get("config", {}).get("prototype", {}).get("reference_policy") != "all"):
        raise ValueError("Cannot resume historical capped ProtoNet training with uncapped references")
    saved = TrainingConfig.from_dict(state["config"]).to_dict()
    requested = config.to_dict()
    for key in sorted(requested.keys() - {"epochs", "device", "workers"}):
        if requested[key] != saved.get(key):
            raise ValueError(f"Resume configuration differs: {key}")
    if config.scheduler == "cosine" and not isinstance(state.get("scheduler_state"), dict):
        raise ValueError("Resume requires cosine scheduler state")
    if config.scheduler == "none" and state.get("scheduler_state") is not None:
        raise ValueError("Unexpected scheduler state for constant learning rate")
    completed = state.get("epoch")
    if type(completed) is not int or not 1 <= completed <= saved["epochs"]:
        raise ValueError("Invalid completed epoch in last.pt")
    if config.epochs < saved["epochs"]:
        raise ValueError("The resume epoch target must keep or increase the saved total")
    if config.architecture == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE and config.epochs != saved["epochs"]:
        raise ValueError("ProtoNet resume requires the original epoch target to preserve curriculum phases")
    original_dataset = state.get("dataset", {})
    if not isinstance(original_dataset, dict) or original_dataset.get("config_sha256") != dataset["config_sha256"]:
        raise ValueError("Dataset configuration fingerprint differs from last.pt")
    if original_dataset != dataset:
        raise ValueError("Dataset manifest, provenance, or split file inventory differs from last.pt")

    history = state.get("history")
    if not isinstance(history, list) or len(history) != completed:
        raise ValueError("Checkpoint history does not match the completed epoch")
    try:
        _json_bytes(history)
        epochs = [row["epoch"] for row in history]
        values = [_selection_value(row["validation"], config.selection_metric) for row in history]
        updates = [row["train"]["optimizer_updates"] for row in history]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid checkpoint history") from exc
    if (epochs != list(range(1, completed + 1))
            or any(type(count) is not int or count <= 0 for count in updates)):
        raise ValueError("Checkpoint history has invalid epochs or optimizer update counts")
    best = (max if config.selection_metric == ACCURACY_SELECTION_METRIC else min)(values)
    if (state.get("best_metric") != best or state.get("best_epoch") != values.index(best) + 1
            or state.get("optimizer_updates") != sum(updates)):
        raise ValueError("Checkpoint history disagrees with the best epoch or optimizer update count")
    counter = completed - state["best_epoch"]
    if "epochs_without_improvement" in state and (
        type(state["epochs_without_improvement"]) is not int
        or state["epochs_without_improvement"] != counter
    ):
        raise ValueError("Checkpoint early-stopping counter disagrees with history")
    reason = state.get("stopping_reason")
    if reason not in (None, "epoch_limit", "early_stopping"):
        raise ValueError("Invalid checkpoint stopping reason")
    if reason == "early_stopping" and (config.patience is None or counter < config.patience):
        raise ValueError("Checkpoint early-stopping reason disagrees with patience")
    if reason == "epoch_limit" and completed != saved["epochs"]:
        raise ValueError("Checkpoint epoch-limit reason disagrees with configuration")
    best_config = TrainingConfig.from_dict(state["best_config"])
    best_weights = state["best_model_state"]
    current_weights = state["model_state"]
    if (best_config.model_spec != config.model_spec or best_config.preprocessing != config.preprocessing
            or best_config.selection_metric != config.selection_metric
            or not isinstance(best_weights, dict) or best_weights.keys() != current_weights.keys()
            or any(not isinstance(weight, torch.Tensor) or not isinstance(current_weights[key], torch.Tensor)
                   or weight.shape != current_weights[key].shape
                   or weight.dtype != current_weights[key].dtype for key, weight in best_weights.items())):
        raise ValueError("Checkpoint best model is incompatible with its architecture")


def _best_checkpoint(last: dict) -> dict:
    epoch = last["best_epoch"]
    history = last["history"][:epoch]
    best = {key: value for key, value in last.items()
            if key not in ("optimizer_state", "best_model_state", "best_config", "rng_state",
                           "best_resolved_device", "scheduler_state")}
    best.update(
        kind="best", epoch=epoch, history=history, config=last["best_config"],
        model_state=last["best_model_state"],
        optimizer_updates=sum(row["train"]["optimizer_updates"] for row in history),
    )
    if "epochs_without_improvement" in last:
        best["epochs_without_improvement"] = 0
    if "stopping_reason" in last:
        best["stopping_reason"] = history[-1].get("stopping_reason")
    if "best_resolved_device" in last:
        best["resolved_device"] = last["best_resolved_device"]
    return best


def _best_matches(path: Path, expected: dict) -> bool:
    try:
        stored = read_checkpoint(path)
        weights = stored.pop("model_state")
    except (OSError, EOFError, pickle.UnpicklingError, RuntimeError, ValueError, TypeError):
        return False
    reference = expected["model_state"]
    return (
        stored == {key: value for key, value in expected.items() if key != "model_state"}
        and weights.keys() == reference.keys()
        and all(isinstance(weights[key], torch.Tensor) and weights[key].dtype == value.dtype
                and torch.equal(weights[key], value) for key, value in reference.items())
    )


def _write_sidecars(path: Path, state: dict) -> None:
    _write_json(path / "history.json", state["history"])
    _write_json(path / "resolved_config.json", state["config"])


@contextmanager
def _run_lock(path: Path) -> Iterator[None]:
    with (path / ".run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another training process owns run {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


@dataclass(frozen=True)
class RunResult:
    model: nn.Module
    optimizer: Optimizer
    history: tuple[dict, ...]
    resumed_from_epoch: int
    optimizer_updates: int
    best_epoch: int
    best_metric: float
    epochs_without_improvement: int = 0
    stopping_reason: str | None = None

    @property
    def completed_epochs(self) -> int:
        return len(self.history)


def run_experiment(
    config: TrainingConfig,
    *,
    resume: bool = False,
    progress: Callable[[str], None] | None = print,
) -> RunResult:
    """Train up to the epoch limit; an already early-stopped run remains stopped."""
    if progress is not None:
        progress(f"Initializing {'resume' if resume else 'fresh training'}: "
                 f"{config.architecture}, target {config.epochs} epochs, "
                 f"cell budget {config.cell_budget}, workers {config.workers}, patience {config.patience}; "
                 f"lr {config.learning_rate:g}, scheduler {config.scheduler}"
                 + (f" (T_max {config.cosine_t_max}, eta_min {config.cosine_eta_min:g})"
                    if config.scheduler == "cosine" else ""))
    device = select_device(config.device)
    if progress is not None:
        progress(f"Device: {device}; opening dataset {config.dataset_root}")
    path = Path(config.run_dir)
    last_path = path / "last.pt"
    if resume and not last_path.is_file():
        raise FileNotFoundError(f"No resumable checkpoint at {last_path}")
    if not resume and path.exists():
        raise FileExistsError(f"Run directory already exists: {path}")

    train_source = BoardDataset(config.dataset_root, config.train_split)
    validation_source = BoardDataset(config.dataset_root, config.validation_split)
    if progress is not None:
        progress(f"Boards: {config.train_split} {len(train_source)}, "
                 f"{config.validation_split} {len(validation_source)}")
    if not len(train_source) or not len(validation_source):
        raise ValueError("Configured training and validation splits must both contain boards")
    dataset = _dataset_identity(train_source, validation_source)
    if not resume:
        path.mkdir(parents=True, exist_ok=False)

    with _run_lock(path):
        state = read_checkpoint(last_path) if resume else None
        if state is not None:
            _check_resume(state, config, dataset)
        implementation = state.get("extraction_implementation", REFERENCE_EXTRACTOR) if state else TORCH_EXTRACTOR
        dataset_type = NativeBoardDataset if implementation == TORCH_EXTRACTOR else TorchBoardDataset
        if progress is not None:
            progress(f"Extraction implementation: {implementation}")
        extraction = config.extraction_options
        loader = {"cell_budget": config.cell_budget, "seed": config.seed, "workers": config.workers}
        train = make_board_loader(dataset_type(train_source, **extraction), shuffle=config.train_shuffle, **loader)
        validation = make_board_loader(
            dataset_type(validation_source, **extraction), shuffle=config.validation_shuffle, **loader,
        )
        seed_training(config.seed)
        model = create_model(config.model_spec, context_aggregation=config.context_aggregation).to(device)
        optimizer = make_optimizer(model, learning_rate=config.learning_rate, weight_decay=config.weight_decay)
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.cosine_t_max, eta_min=config.cosine_eta_min
        ) if config.scheduler == "cosine" else None)
        history, completed, updates = [], 0, 0
        best_epoch = 0
        best_metric = -math.inf if config.selection_metric == ACCURACY_SELECTION_METRIC else math.inf
        counter, stopping_reason = 0, None
        best_weights, best_config, best_device = None, None, None
        run_id = uuid4().hex
        if state is not None:
            if config.architecture == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE and "all_blank_bias" not in state["model_state"]:
                raise ValueError("Cannot resume legacy ProtoNet optimizer state without the all-blank bias parameter")
            model.load_state_dict(state["model_state"], strict=True)
            optimizer.load_state_dict(state["optimizer_state"])
            if scheduler is not None:
                scheduler.load_state_dict(state["scheduler_state"])
            history, completed, updates = list(state["history"]), state["epoch"], state["optimizer_updates"]
            best_epoch, best_metric = state["best_epoch"], state["best_metric"]
            counter = completed - best_epoch
            stopping_reason = state.get("stopping_reason")
            best_weights, best_config = state["best_model_state"], state["best_config"]
            best_device = state.get("best_resolved_device")
            run_id = state["run_id"]
            best = _best_checkpoint(state)
            if not _best_matches(path / "best.pt", best):
                _save_checkpoint(path / "best.pt", best)
            _write_sidecars(path, state)
            _restore_rng(state["rng_state"], device, train, validation)
            del best, state

        if (stopping_reason == "early_stopping"
                or (config.patience is not None and counter >= config.patience)):
            if progress is not None:
                progress(f"Already stopped early at epoch {completed}; best epoch {best_epoch}, "
                         f"{config.selection_metric}={best_metric:.6f}; patience {counter}/{config.patience}; "
                         "termination: early_stopping")
            model.eval()
            return RunResult(model, optimizer, tuple(history), completed, updates, best_epoch,
                             best_metric, counter, "early_stopping")

        resolved = config.to_dict()
        model_config = asdict(config.model_spec)
        model_config.pop("architecture")
        for record in iter_fit_epochs(
            model, train, validation, device=device, optimizer=optimizer, epochs=config.epochs,
            completed_epochs=completed, scheduler=scheduler, progress=progress,
            **({"prototype_settings": config.prototype, "prototype_seed": config.seed}
               if config.architecture == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE else {}),
        ):
            try:
                row = json.loads(_json_bytes({
                    "epoch": record.epoch, "learning_rate": record.learning_rate, "train": _epoch_summary(record.train),
                    "validation": _epoch_summary(record.validation),
                }))
            except ValueError as exc:
                raise ValueError(f"Cannot publish nonfinite metrics for epoch {record.epoch}") from exc
            metric = _selection_value(row["validation"], config.selection_metric)
            weights = _cpu_weights(model)
            improved = (metric > best_metric if config.selection_metric == ACCURACY_SELECTION_METRIC
                        else metric < best_metric)
            if improved:
                best_epoch, best_metric = record.epoch, metric
                best_weights, best_config = weights, resolved
                best_device = str(device)
                counter = 0
            else:
                counter += 1
            stopped = config.patience is not None and counter >= config.patience
            stopping_reason = "early_stopping" if stopped else (
                "epoch_limit" if record.epoch == config.epochs else None)
            row["epochs_without_improvement"] = counter
            row["stopping_reason"] = stopping_reason
            updates += record.train.optimizer_updates
            history.append(row)
            state = {
                "checkpoint_version": CHECKPOINT_VERSION, "kind": "last", "run_id": run_id,
                "architecture": config.architecture, "model_config": model_config, "model_state": weights,
                "optimizer_state": optimizer.state_dict(), "epoch": record.epoch, "optimizer_updates": updates,
                "best_epoch": best_epoch, "best_metric": best_metric, "selection_metric": config.selection_metric,
                "history": history, "config": resolved, "labels": label_contract(),
                "preprocessing": config.preprocessing, "dataset": dataset,
                "extraction_implementation": implementation,
                "epochs_without_improvement": counter, "stopping_reason": stopping_reason,
                "best_model_state": best_weights, "best_config": best_config,
                "rng_state": _rng_snapshot(device, train, validation),
                "resolved_device": str(device), "best_resolved_device": best_device,
            }
            if scheduler is not None:
                state["scheduler_state"] = scheduler.state_dict()
            _save_checkpoint(last_path, state)
            if improved:
                _save_checkpoint(path / "best.pt", _best_checkpoint(state))
            _write_sidecars(path, state)
            if progress is not None:
                progress(f"  best epoch {best_epoch} {config.selection_metric}={best_metric:.6f}; "
                         f"patience {counter}/{config.patience if config.patience is not None else 'none'}")
            if stopped:
                break
        model.eval()
        if stopping_reason is None and len(history) >= config.epochs:
            stopping_reason = "epoch_limit"
        if progress is not None:
            progress(f"Completed {len(history)} epochs; stopped early: {stopping_reason == 'early_stopping'}; "
                     f"termination: {stopping_reason}")
        return RunResult(model, optimizer, tuple(history), completed, updates, best_epoch, best_metric,
                         counter, stopping_reason)
