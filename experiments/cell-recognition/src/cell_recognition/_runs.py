"""Internal epoch-boundary run management for content and surface comparison."""

from dataclasses import asdict
import json
import sys
from pathlib import Path
from pickle import UnpicklingError
from time import perf_counter
from uuid import uuid4

import torch

from .checkpoints import _save_checkpoint, _write_json
from .dataset import BoardDataset
from .dataset.validation import validate_dataset
from .dataset.schema import label_contract
from .experiment import (
    _cpu_weights, _dataset_identity, _restore_rng, _rng_snapshot, _run_lock,
)
from .training import make_optimizer, seed_training, select_device


def _read_run(run_dir, checkpoint, reader):
    if checkpoint not in ("best", "last"):
        raise ValueError("Expected best or last checkpoint")
    return reader(Path(run_dir) / f"{checkpoint}.pt")


def _inspection(state):
    return {key: state[key] for key in (
        "format", "run_id", "architecture", "config", "dataset", "resolved_device",
        "completed_epochs", "updates", "best_epoch", "best_loss", "selection_metric", "history",
    )}


def _sources(root, config):
    train = BoardDataset(root, config.train_split)
    validation = BoardDataset(root, config.validation_split)
    identity = _dataset_identity(train, validation)
    if getattr(config, "atlas_root", None) is not None:
        from .data.atlases import AtlasDataset
        train = AtlasDataset(config.atlas_root, train)
        identity["atlas_train"] = train.identity
    return train, validation, identity


def _evaluate_run(state, config, split, device, dataset_root, load_model, make_loader, evaluate, *, progress=False):
    if split not in (config.validation_split, config.test_split):
        raise ValueError("Expected a validation or test split")
    root = Path(config.dataset_root if dataset_root is None else dataset_root).resolve()
    if progress:
        print(f"Checking dataset identity and images: {root} ({config.extraction_implementation})",
              file=sys.stderr, flush=True)
    _, validation, identity = _sources(root, config)
    if identity != state["dataset"]:
        raise ValueError("Evaluation dataset identity differs from checkpoint")
    report = validate_dataset(root, level="images")
    if not report["valid"]:
        raise ValueError(f"Evaluation dataset failed image validation: {report['errors']}")
    source = validation if split == config.validation_split else BoardDataset(root, split)
    model, _ = load_model(state, device)
    options = {"description": f"evaluation {split}"} if progress else {}
    result = evaluate(model, make_loader(source, config), config, **options)
    if _sources(root, config)[2] != state["dataset"]:
        raise ValueError("Evaluation dataset identity changed during evaluation")
    return result


def _best_checkpoint(state):
    best = {key: value for key, value in state.items()
            if key not in ("optimizer_state", "scheduler_state", "rng", "best_weights")}
    best["model_state"] = state["best_weights"]
    best["completed_epochs"] = state["best_epoch"]
    best["history"] = state["history"][:state["best_epoch"]]
    best["updates"] = sum(record["train"]["updates"] for record in best["history"])
    return best


def _best_matches(path, expected, reader):
    try:
        stored = reader(path)
        weights = stored.pop("model_state")
    except (OSError, EOFError, UnpicklingError, RuntimeError, ValueError, TypeError, KeyError):
        return False
    reference = expected["model_state"]
    return (
        stored == {key: value for key, value in expected.items() if key != "model_state"}
        and isinstance(weights, dict) and weights.keys() == reference.keys()
        and all(isinstance(weights[key], torch.Tensor) and weights[key].dtype == value.dtype
                and torch.equal(weights[key], value) for key, value in reference.items())
    )


def _recover_artifacts(path, state, reader):
    best = _best_checkpoint(state)
    if not _best_matches(path / "best.pt", best, reader):
        _save_checkpoint(path / "best.pt", best)
    for key in ("history", "config"):
        target = path / f"{key}.json"
        try:
            saved = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = None
        if saved != json.loads(json.dumps(state[key])):
            _write_json(target, state[key])


def _save_epoch(path, state):
    _save_checkpoint(path / "last.pt", state)
    _save_checkpoint(path / "best.pt", _best_checkpoint(state))
    _write_json(path / "history.json", state["history"])
    _write_json(path / "config.json", state["config"])


def _run_epochs(config, resume, format_id, reader, architectures, make_loader, train_epoch,
                evaluate, selection_metric, validation_loss, *, progress=None, labels=None):
    path = Path(config.run_dir)
    device = select_device(config.device)
    if progress is not None:
        print(f"Device: {device}; opening dataset {config.dataset_root}", file=sys.stderr, flush=True)
    source, validation, identity = _sources(config.dataset_root, config)
    if not len(validation) or not (source.cells if "atlas_train" in identity else len(source)):
        raise ValueError("Configured training and validation splits must both contain samples")
    if not resume:
        path.mkdir(parents=True, exist_ok=False)
    with _run_lock(path):
        state = _read_run(path, "last", reader) if resume else None
        settings = asdict(config)
        if state is not None:
            previous = state["config"]
            if any(previous[key] != value for key, value in settings.items()
                   if key not in ("epochs", "device")):
                raise ValueError("Incompatible resume configuration or architecture")
            if identity != state["dataset"] or config.epochs < state["completed_epochs"]:
                raise ValueError("Incompatible dataset or epoch count")
            _recover_artifacts(path, state, reader)
            if config.epochs == state["completed_epochs"]:
                return _inspection(_read_run(path, "last", reader))
        if progress is not None:
            count = f"{source.cells} cells" if "atlas_train" in identity else f"{len(source)} boards"
            print(f"Preparing loaders: {config.train_split} {count}, "
                  f"{config.validation_split} {len(validation)} boards; "
                  f"{config.extraction_method} ({config.extraction_implementation})",
                  file=sys.stderr, flush=True)
        train = make_loader(source, config, training=True)
        val = make_loader(validation, config)
        seed_training(config.seed)
        model = architectures[config.architecture]().to(device)
        optimizer = make_optimizer(model, learning_rate=config.learning_rate, weight_decay=config.weight_decay)
        scheduler = None
        if config.scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, config.cosine_t_max, eta_min=config.cosine_eta_min,
            )
        if state is None:
            state = dict(
                format=format_id, run_id=uuid4().hex, architecture=config.architecture,
                labels=label_contract() if labels is None else labels, dataset=identity, history=[], completed_epochs=0,
                updates=0, best_loss=float("inf"), selection_metric=selection_metric,
            )
        else:
            model.load_state_dict(state["model_state"], strict=True)
            optimizer.load_state_dict(state["optimizer_state"])
            if scheduler is not None:
                scheduler.load_state_dict(state["scheduler_state"])
            _restore_rng(state["rng"], device, train, val)

        for epoch in range(state["completed_epochs"] + 1, config.epochs + 1):
            rate = optimizer.param_groups[0]["lr"]
            started = perf_counter()
            suffix = f"epoch {epoch}/{config.epochs}"
            options = {"description": f"train {suffix}"} if progress is not None else {}
            training = train_epoch(model, train, optimizer, config, epoch, **options)
            options = {"description": f"validation {suffix}"} if progress is not None else {}
            evaluation = evaluate(model, val, config, **options)
            if scheduler is not None:
                scheduler.step()
            duration = perf_counter() - started
            state["history"].append(dict(epoch=epoch, learning_rate=rate, train=training,
                                         validation=evaluation))
            state.update(
                config=settings, resolved_device=str(device), completed_epochs=epoch,
                updates=state["updates"] + training["updates"], model_state=_cpu_weights(model),
                optimizer_state=optimizer.state_dict(),
                scheduler_state=scheduler.state_dict() if scheduler is not None else None,
                rng=_rng_snapshot(device, train, val),
            )
            loss = validation_loss(evaluation)
            if loss < state["best_loss"]:
                state.update(best_epoch=epoch, best_loss=loss, best_weights=state["model_state"])
            _save_epoch(path, state)
            if progress is not None:
                progress(dict(state["history"][-1], total_epochs=config.epochs, duration=duration))
        return _inspection(_read_run(path, "last", reader))
