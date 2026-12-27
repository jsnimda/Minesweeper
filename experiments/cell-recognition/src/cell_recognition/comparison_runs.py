"""Epoch-boundary surface comparison runs, independent of classifier checkpoints."""

import torch

from .checkpoints import REFERENCE_EXTRACTOR
from ._runs import _evaluate_run, _inspection, _read_run, _run_epochs
from .comparison_training import (
    ARCHITECTURES, ComparisonConfig, evaluate_comparison, make_comparison_loader,
    train_comparison_epoch,
)
from .dataset.schema import label_contract
from .training import select_device

FORMAT = "surface-comparison-v1"


def read_comparison_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != FORMAT:
        raise ValueError("Expected a surface comparison checkpoint")
    state["config"].setdefault("extraction_implementation", REFERENCE_EXTRACTOR)
    config = ComparisonConfig(**state["config"])
    if state["architecture"] != config.architecture or state["labels"] != label_contract():
        raise ValueError("Incompatible comparison architecture or labels")
    if state["completed_epochs"] != len(state["history"]):
        raise ValueError("Inconsistent comparison history")
    return state


def inspect_comparison_run(run_dir, checkpoint="last"):
    """Read saved metadata and epoch metrics without opening the dataset."""
    state = _read_run(run_dir, checkpoint, read_comparison_checkpoint)
    return _inspection(state)


def load_comparison_model(run_dir, checkpoint="best", device="auto"):
    state = _read_run(run_dir, checkpoint, read_comparison_checkpoint)
    return _load_model(state, device)


def _load_model(state, device):
    model = ARCHITECTURES[state["architecture"]]()
    model.load_state_dict(state["model_state"], strict=True)
    return model.to(select_device(device)).eval(), ComparisonConfig(**state["config"])


def evaluate_comparison_run(run_dir, split="test", checkpoint="best", device="auto", *, dataset_root=None, progress=False):
    """Validate the original or relocated dataset against the train/val inventory.

    Test files undergo dataset validation but have no historical checkpoint fingerprint.
    """
    state = _read_run(run_dir, checkpoint, read_comparison_checkpoint)
    return _evaluate_run(state, ComparisonConfig(**state["config"]), split, device, dataset_root,
                         _load_model, make_comparison_loader, evaluate_comparison, progress=progress)


def run_comparison_experiment(config, *, resume=False, progress=None):
    """Train through config.epochs, extending an existing run only on explicit resume."""
    return _run_epochs(config, resume, FORMAT, read_comparison_checkpoint, ARCHITECTURES,
                       make_comparison_loader, train_comparison_epoch, evaluate_comparison,
                       "validation.primary.loss", lambda result: result["primary"]["loss"], progress=progress)
