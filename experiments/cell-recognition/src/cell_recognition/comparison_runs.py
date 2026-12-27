"""Epoch-boundary surface comparison runs, independent of classifier checkpoints."""

from dataclasses import asdict
import json
from pathlib import Path
from pickle import UnpicklingError
from uuid import uuid4

import torch

from .checkpoints import _save_checkpoint, _write_json
from .comparison_training import (
    ARCHITECTURES, ComparisonConfig, evaluate_comparison, make_comparison_loader,
    train_comparison_epoch,
)
from .dataset import BoardDataset
from .dataset.validation import validate_dataset
from .dataset.schema import label_contract
from .experiment import (
    _cpu_weights, _dataset_identity, _restore_rng, _rng_snapshot, _run_lock,
)
from .training import make_optimizer, seed_training, select_device

FORMAT = "surface-comparison-v1"


def read_comparison_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != FORMAT:
        raise ValueError("Expected a surface comparison checkpoint")
    config = ComparisonConfig(**state["config"])
    if state["architecture"] != config.architecture or state["labels"] != label_contract():
        raise ValueError("Incompatible comparison architecture or labels")
    if state["completed_epochs"] != len(state["history"]):
        raise ValueError("Inconsistent comparison history")
    return state


def _read_run(run_dir, checkpoint):
    if checkpoint not in ("best", "last"):
        raise ValueError("Expected best or last checkpoint")
    return read_comparison_checkpoint(Path(run_dir) / f"{checkpoint}.pt")


def inspect_comparison_run(run_dir, checkpoint="last"):
    """Read saved metadata and epoch metrics without opening the dataset."""
    state = _read_run(run_dir, checkpoint)
    return {key: state[key] for key in (
        "format", "run_id", "architecture", "config", "dataset", "resolved_device",
        "completed_epochs", "updates", "best_epoch", "best_loss", "selection_metric", "history",
    )}


def load_comparison_model(run_dir, checkpoint="best", device="auto"):
    state = _read_run(run_dir, checkpoint)
    return _load_model(state, device)


def _load_model(state, device):
    model = ARCHITECTURES[state["architecture"]]()
    model.load_state_dict(state["model_state"], strict=True)
    return model.to(select_device(device)).eval(), ComparisonConfig(**state["config"])


def evaluate_comparison_run(run_dir, split="test", checkpoint="best", device="auto", *, dataset_root=None):
    """Validate the original or relocated dataset against the train/val inventory.

    Test files undergo dataset validation but have no historical checkpoint fingerprint.
    """
    state = _read_run(run_dir, checkpoint)
    config = ComparisonConfig(**state["config"])
    if split not in (config.validation_split, config.test_split):
        raise ValueError("Expected a validation or test split")
    root = Path(config.dataset_root if dataset_root is None else dataset_root).resolve()
    train = BoardDataset(root, config.train_split)
    validation = BoardDataset(root, config.validation_split)
    if _dataset_identity(train, validation) != state["dataset"]:
        raise ValueError("Evaluation dataset identity differs from comparison checkpoint")
    report = validate_dataset(root, level="images")
    if not report["valid"]:
        raise ValueError(f"Evaluation dataset failed image validation: {report['errors']}")
    source = validation if split == config.validation_split else BoardDataset(root, split)
    model, _ = _load_model(state, device)
    result = evaluate_comparison(model, make_comparison_loader(source, config), config)
    if _dataset_identity(train, validation) != state["dataset"]:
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


def _best_matches(path, expected):
    try:
        stored = read_comparison_checkpoint(path)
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


def _recover_artifacts(path, state):
    best = _best_checkpoint(state)
    if not _best_matches(path / "best.pt", best):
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


def run_comparison_experiment(config, *, resume=False):
    """Train through config.epochs, extending an existing run only on explicit resume."""
    path = Path(config.run_dir)
    device = select_device(config.device)
    source = BoardDataset(config.dataset_root, config.train_split)
    validation = BoardDataset(config.dataset_root, config.validation_split)
    identity = _dataset_identity(source, validation)
    if not resume:
        path.mkdir(parents=True, exist_ok=False)
    with _run_lock(path):
        state = _read_run(path, "last") if resume else None
        settings = asdict(config)
        if state is not None:
            previous = state["config"]
            if any(previous[key] != value for key, value in settings.items()
                   if key not in ("epochs", "device")):
                raise ValueError("Incompatible comparison resume configuration or architecture")
            if identity != state["dataset"] or config.epochs < state["completed_epochs"]:
                raise ValueError("Incompatible dataset or epoch count")
            _recover_artifacts(path, state)
            if config.epochs == state["completed_epochs"]:
                return inspect_comparison_run(path)
        train = make_comparison_loader(source, config, training=True)
        val = make_comparison_loader(validation, config)
        seed_training(config.seed)
        model = ARCHITECTURES[config.architecture]().to(device)
        optimizer = make_optimizer(model, learning_rate=config.learning_rate, weight_decay=config.weight_decay)
        scheduler = None
        if config.scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, config.cosine_t_max, eta_min=config.cosine_eta_min,
            )
        if state is None:
            state = dict(
                format=FORMAT, run_id=uuid4().hex, architecture=config.architecture,
                labels=label_contract(), dataset=identity, history=[], completed_epochs=0,
                updates=0, best_loss=float("inf"), selection_metric="validation.primary.loss",
            )
        else:
            model.load_state_dict(state["model_state"], strict=True)
            optimizer.load_state_dict(state["optimizer_state"])
            if scheduler is not None:
                scheduler.load_state_dict(state["scheduler_state"])
            _restore_rng(state["rng"], device, train, val)

        for epoch in range(state["completed_epochs"] + 1, config.epochs + 1):
            rate = optimizer.param_groups[0]["lr"]
            training = train_comparison_epoch(model, train, optimizer, config, epoch)
            evaluation = evaluate_comparison(model, val, config)
            if scheduler is not None:
                scheduler.step()
            state["history"].append(dict(epoch=epoch, learning_rate=rate, train=training,
                                         validation=evaluation))
            state.update(
                config=settings, resolved_device=str(device), completed_epochs=epoch,
                updates=state["updates"] + training["updates"], model_state=_cpu_weights(model),
                optimizer_state=optimizer.state_dict(),
                scheduler_state=scheduler.state_dict() if scheduler is not None else None,
                rng=_rng_snapshot(device, train, val),
            )
            loss = evaluation["primary"]["loss"]
            if loss < state["best_loss"]:
                state.update(best_epoch=epoch, best_loss=loss, best_weights=state["model_state"])
            _save_epoch(path, state)
        return inspect_comparison_run(path)
