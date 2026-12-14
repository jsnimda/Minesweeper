"""Versioned state-dict checkpoints and dataset-independent inference loading."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

import torch
from torch import nn

from .config import TrainingConfig
from .dataset.schema import label_contract
from .models import ModelSpec, create_model
from .models.architecture import ADAPTIVE_SURFACE_PROTO_ARCHITECTURE
from .training import select_device

CHECKPOINT_VERSION = 1
REFERENCE_EXTRACTOR = "numpy-reference-v1"
TORCH_EXTRACTOR = "torch-separable-v1"


def _checkpoint_spec(checkpoint: dict) -> ModelSpec:
    parameters = checkpoint.get("model_config")
    expected_fields = {field.name for field in fields(ModelSpec)} - {"architecture"}
    if not isinstance(parameters, dict) or parameters.keys() != expected_fields:
        raise ValueError("Checkpoint requires explicit model constructor settings")
    spec = ModelSpec(architecture=checkpoint.get("architecture"), **parameters)
    if {key: value for key, value in asdict(spec).items() if key != "architecture"} != parameters:
        raise ValueError("Checkpoint requires resolved model constructor settings")
    return spec


def read_checkpoint(path: str | Path) -> dict:
    """Read a trusted experiment checkpoint on CPU using PyTorch's restricted loader."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    version = checkpoint.get("checkpoint_version") if isinstance(checkpoint, dict) else None
    if type(version) is not int or version != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported cell-recognition checkpoint version: {version!r}")
    spec = _checkpoint_spec(checkpoint)
    if checkpoint.get("labels") != label_contract():
        raise ValueError("Checkpoint label taxonomy differs from the canonical class ordering")
    saved = checkpoint.get("config")
    config = TrainingConfig.from_checkpoint(saved)
    legacy_fields = {"patience", "scheduler", "cosine_t_max", "cosine_eta_min", "context_aggregation"}
    if not spec.is_adaptive:
        legacy_fields.add("extraction_method")
    if spec.architecture == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE and "prototype" not in saved:
        legacy_fields.add("prototype")
    if saved.keys() | legacy_fields != config.to_dict().keys():
        raise ValueError("Checkpoint requires a complete resolved training configuration")
    resolved_saved = config.to_dict()
    if "prototype" in legacy_fields:
        resolved_saved.pop("prototype")
    if "context_aggregation" not in saved:
        resolved_saved.pop("context_aggregation")
    # Validate historical prototype fields as saved while allowing inference
    # loading; resuming these capped runs is rejected separately.
    if (spec.architecture == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE and "prototype" in saved
            and "reference_policy" not in saved["prototype"]):
        resolved_saved["prototype"] = dict(resolved_saved["prototype"])
        resolved_saved["prototype"].pop("reference_policy")
        if "reference_limit" in saved["prototype"]:
            resolved_saved["prototype"]["reference_limit"] = saved["prototype"]["reference_limit"]
        for name in ("supervision_strategy", "consistency_weight"):
            if name not in saved["prototype"]:
                resolved_saved["prototype"].pop(name)
    if spec.is_adaptive and saved != resolved_saved:
        raise ValueError("Adaptive checkpoint requires fully resolved training settings")
    if config.model_spec != spec:
        raise ValueError("Checkpoint architecture differs from its resolved configuration")
    if checkpoint.get("preprocessing") != config.preprocessing:
        raise ValueError("Checkpoint extraction or preprocessing contract differs from its resolved configuration")
    if spec.is_adaptive and "extraction_implementation" not in checkpoint:
        raise ValueError("Adaptive checkpoint requires explicit extraction implementation")
    if checkpoint.get("extraction_implementation", REFERENCE_EXTRACTOR) not in (REFERENCE_EXTRACTOR, TORCH_EXTRACTOR):
        raise ValueError("Unknown checkpoint extraction implementation")
    if checkpoint.get("selection_metric") != config.selection_metric:
        raise ValueError("Checkpoint selection metric differs from its resolved configuration")
    if checkpoint.get("kind") not in ("last", "best"):
        raise ValueError("Unknown cell-recognition checkpoint kind")
    if not isinstance(checkpoint.get("model_state"), dict):
        raise ValueError("Checkpoint requires a model state_dict")
    epoch, history = checkpoint.get("epoch"), checkpoint.get("history")
    if (type(epoch) is not int or epoch <= 0 or not isinstance(history, list) or len(history) != epoch
            or not isinstance(history[-1], dict) or history[-1].get("epoch") != epoch
            or not isinstance(history[-1].get("validation"), dict)):
        raise ValueError("Checkpoint requires validation history through its completed epoch")
    return checkpoint


@dataclass(frozen=True)
class LoadedModel:
    model: nn.Module
    spec: ModelSpec
    metadata: dict


def load_model_from_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device,
    expected_spec: ModelSpec | None = None,
) -> LoadedModel:
    """Reconstruct a model for inference without opening a dataset or optimizer."""
    checkpoint = read_checkpoint(path)
    spec = _checkpoint_spec(checkpoint)
    if expected_spec is not None and spec != expected_spec:
        raise ValueError("Checkpoint architecture differs from the requested model")
    device = select_device(device)
    model = create_model(spec, context_aggregation=(checkpoint.get("config") or {}).get("context_aggregation", "mean_std"))
    state = checkpoint["model_state"]
    if spec.architecture == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE and "all_blank_bias" not in state:
        state = dict(state, all_blank_bias=torch.zeros_like(model.all_blank_bias))
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    metadata = {key: checkpoint[key] for key in (
        "checkpoint_version", "kind", "run_id", "architecture", "epoch", "optimizer_updates",
        "best_epoch", "best_metric", "selection_metric", "preprocessing", "labels", "dataset", "config",
    )}
    metadata["validation"] = checkpoint["history"][-1]["validation"]
    metadata["resolved_device"] = checkpoint.get("resolved_device")
    metadata["extraction_implementation"] = checkpoint.get("extraction_implementation", REFERENCE_EXTRACTOR)
    return LoadedModel(model, spec, metadata)


def _atomic_write(path: Path, write: Callable[[BinaryIO], None]) -> None:
    """Publish one fully written file by atomic replacement in its own directory."""
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _save_checkpoint(path: Path, state: dict) -> None:
    _atomic_write(path, lambda stream: torch.save(state, stream))


def _write_json(path: Path, value: dict | list) -> None:
    raw = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write(path, lambda stream: stream.write(raw))
