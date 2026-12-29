"""Dedicated content checkpoints and epoch-boundary runs."""

import torch

from .checkpoints import REFERENCE_EXTRACTOR
from ._runs import _evaluate_run, _inspection, _read_run, _run_epochs
from .content_training import (
    ARCHITECTURE, ContentConfig, evaluate_content, make_content_loader, train_content_epoch,
)
from .dataset.schema import label_contract
from .models import AdaptiveContentNet
from .training import select_device

FORMAT = "adaptive-content-v1"


def read_content_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != FORMAT:
        raise ValueError("Expected a content checkpoint")
    state["config"].setdefault("extraction_implementation", REFERENCE_EXTRACTOR)
    state["config"].setdefault("atlas_root", None)
    config = ContentConfig(**state["config"], _resolve_paths=False)
    if state["architecture"] != config.architecture or state["labels"] != label_contract():
        raise ValueError("Incompatible content architecture or labels")
    if state["selection_metric"] != "validation.loss" or state["completed_epochs"] != len(state["history"]):
        raise ValueError("Inconsistent content history or selection metric")
    return state


def inspect_content_run(run_dir, checkpoint="last"):
    """Read metadata and history without opening the dataset."""
    return _inspection(_read_run(run_dir, checkpoint, read_content_checkpoint))


def _load_model(state, device):
    model = AdaptiveContentNet()
    model.load_state_dict(state["model_state"], strict=True)
    return model.to(select_device(device)).eval(), ContentConfig(**state["config"], _resolve_paths=False)


def load_content_model(run_dir, checkpoint="best", device="auto"):
    return _load_model(_read_run(run_dir, checkpoint, read_content_checkpoint), device)


def evaluate_content_run(run_dir, split="test", checkpoint="best", device="auto", *, dataset_root=None, progress=False):
    """Check train/val inventory and validate dataset images before evaluation."""
    state = _read_run(run_dir, checkpoint, read_content_checkpoint)
    state["config"].setdefault("extraction_implementation", REFERENCE_EXTRACTOR)
    config = ContentConfig(**state["config"], _resolve_paths=False)
    return _evaluate_run(state, config, split, device, dataset_root, _load_model,
                         make_content_loader, evaluate_content, progress=progress)


def run_content_experiment(config, *, resume=False, progress=None):
    """Train through the requested epoch, resuming only from last.pt."""
    if not isinstance(config, ContentConfig):
        raise TypeError("Expected ContentConfig")
    return _run_epochs(config, resume, FORMAT, read_content_checkpoint,
                       {ARCHITECTURE: AdaptiveContentNet}, make_content_loader,
                       train_content_epoch, evaluate_content, "validation.loss",
                       lambda result: result["loss"], progress=progress)
