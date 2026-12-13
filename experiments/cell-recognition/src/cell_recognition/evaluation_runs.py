"""Named, dataset-independent evaluation of persisted cell-recognition runs.

Reuse validates all dataset metadata and hashes selected files without decoding
images. New evaluations additionally run the production image validator.
Incomplete or incompatible destinations are never overwritten.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from zipfile import BadZipFile

import numpy as np

from .checkpoints import (REFERENCE_EXTRACTOR, TORCH_EXTRACTOR, _atomic_write, _write_json,
                          load_model_from_checkpoint, read_checkpoint)
from .config import TrainingConfig
from .data import NativeBoardDataset, make_board_loader
from .dataset import BoardDataset, validate_dataset
from .evaluation_performance import EvaluationTimings
from .evaluation_predictions import PredictionCollector, load_predictions, validate_predictions, order_predictions
from .experiment import _epoch_summary
from .models.architecture import (ADAPTIVE_SURFACE_FILM_ARCHITECTURE, ADAPTIVE_SURFACE_PROTO_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE,
                                  INDEPENDENT_ARCHITECTURE)
from .training import evaluate_epoch, select_device
from .prototype_evaluation import PrototypeCollector, summarize_prototype

EVALUATION_VERSION = 2
ARCHITECTURES = {
    "independent": INDEPENDENT_ARCHITECTURE,
    "dual_head": DUAL_HEAD_ARCHITECTURE,
    "board_context": BOARD_CONTEXT_ARCHITECTURE,
    "adaptive_surface_film": ADAPTIVE_SURFACE_FILM_ARCHITECTURE,
    "adaptive_surface_proto": ADAPTIVE_SURFACE_PROTO_ARCHITECTURE,
}


def _hash(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _name(value, label):
    if (not isinstance(value, str) or not value or value in (".", "..")
            or Path(value).name != value or "/" in value or "\\" in value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


class IndexedBoards:
    """A stable board subset retaining the metadata interface used by the sampler."""

    def __init__(self, source, indices):
        self.source = source
        self.indices = tuple(indices)
        self.split = source.split
        self.sample_ids = tuple(source.sample_ids[i] for i in self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.source[self.indices[index]]

    def load_metadata(self, index):
        return self.source.load_metadata(self.indices[index])


def select_indices(count, limit, seed):
    """Sample complete boards without replacement, in original inventory order."""
    if type(count) is not int or count < 0:
        raise ValueError("count must be a nonnegative integer")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit must be a positive integer or None")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    return tuple(sorted(Random(seed).sample(range(count), min(count, limit)))) if limit is not None else tuple(range(count))


def _implementation():
    root = Path(__file__).parent
    files = ("evaluation_runs.py", "evaluation_predictions.py", "evaluation_performance.py", "training.py", "metrics.py", "decoding.py",
             "losses.py", "labels.py", "extraction.py", "torch_extraction.py", "config.py", "data/native.py", "data/batch.py", "data/sampler.py",
             "data/board.py", "dataset/loader.py", "dataset/validation.py", "dataset/schema.py",
             "models/architecture.py", "models/encoder.py", "models/independent.py",
             "models/dual_head.py", "models/board_context.py", "models/adaptive_encoder.py",
             "models/adaptive_surface_film.py", "models/adaptive_surface_proto.py", "prototype_evaluation.py")
    return {name: _hash(root / name) for name in files}


def _dataset_identity(root, sources, selected):
    manifest = sources["val"].manifest
    digest = sha256()
    for split in ("val", "test"):
        for sample_id in selected[split].sample_ids:
            for filename in ("annotation.json", "image.png"):
                relative = f"{split}/{sample_id}/{filename}"
                digest.update(json.dumps([relative, _hash(root / relative)], separators=(",", ":")).encode())
                digest.update(b"\n")
    return {
        "dataset_name": manifest["dataset_name"],
        "schema_version": manifest["schema_version"],
        "config_sha256": manifest["config_sha256"],
        "manifest_sha256": _hash(root / "dataset.json"),
        "selected_content_sha256": digest.hexdigest(),
        "split_inventory": {split: list(sources[split].sample_ids) for split in ("val", "test")},
        "selected_sample_ids": {split: list(selected[split].sample_ids) for split in ("val", "test")},
    }


@dataclass(frozen=True)
class EvaluationResult:
    provenance: dict
    reports: dict
    predictions: dict
    reused: bool
    performance: dict
    prototype_predictions: dict | None = None

    @property
    def available_splits(self):
        return tuple(self.reports)

    @property
    def sample_ids(self):
        return self.provenance["evaluation_dataset"]["selected_sample_ids"]


def _existing_error(path):
    return ValueError(f"Incomplete, corrupted or incompatible evaluation at {path}; preserve it and choose a different evaluation name")


def _check_dataset_predictions(predictions, source, factorized):
    arrays = predictions.arrays
    for index in range(len(source)):
        metadata = source.load_metadata(index)
        if (arrays["board_id"][index] != metadata.board_id
                or arrays["game_state_id"][index] != metadata.game_state_id
                or arrays["shape"][index].tolist() != [metadata.rows, metadata.columns]):
            raise ValueError("Prediction board identity differs from dataset")
        board = predictions.board(index)
        fields = {"visible_true": metadata.visible}
        if factorized:
            fields.update(surface_true=metadata.surface, surface_valid=metadata.surface_valid,
                          content_true=metadata.content)
        if any(not np.array_equal(board[name], values) for name, values in fields.items()):
            raise ValueError("Prediction targets differ from dataset annotations")


def _read_existing(root, expected, factorized, selected=None):
    try:
        complete = json.loads((root / "complete.json").read_text(encoding="utf-8"))
        if complete != {"version": EVALUATION_VERSION, "splits": expected["available_splits"]}:
            raise ValueError("Completion marker differs")
        if {p.name for p in root.iterdir()} != set(expected["available_splits"]) | {"complete.json"}:
            raise ValueError("Unexpected evaluation contents")
        reports, predictions, performance, prototype_predictions = {}, {}, {}, {}
        for split in expected["available_splits"]:
            directory = root / split
            files = {p.name for p in directory.iterdir()}
            required = {"metadata.json", "report.json", "predictions.npz", "performance.json"}
            if files not in (required, required | {"prototype_predictions.npz"}):
                raise ValueError("Unexpected split contents")
            metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
            if (metadata["provenance"] != expected or metadata["split"] != split
                    or metadata["report_sha256"] != _hash(directory / "report.json")
                    or metadata["predictions_sha256"] != _hash(directory / "predictions.npz")
                    or metadata["performance_sha256"] != _hash(directory / "performance.json")):
                raise ValueError("Evaluation identity or integrity differs")
            report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
            predictions[split] = load_predictions(directory / "predictions.npz", split=split,
                sample_ids=expected["evaluation_dataset"]["selected_sample_ids"][split], factorized=factorized,
                report=report)
            if 'prototype_predictions.npz' in files:
                if metadata.get('prototype_predictions_sha256') != _hash(directory / 'prototype_predictions.npz'):
                    raise ValueError('ProtoNet diagnostics integrity differs')
                with np.load(directory / 'prototype_predictions.npz', allow_pickle=False) as saved:
                    diagnostics = {key: saved[key] for key in saved.files}
                summary = report.get('prototype_diagnostics')
                if not isinstance(summary, dict):
                    raise ValueError('Missing ProtoNet diagnostic report')
                if 'blank_candidate' in diagnostics and summarize_prototype(predictions[split], diagnostics, summary['all_blank_prior']['bias']) != summary:
                    raise ValueError('ProtoNet diagnostics differ from saved report')
                if ('blank_candidate' in diagnostics) != ('blank_candidates' in summary):
                    raise ValueError('Incompatible ProtoNet diagnostic version')
                prototype_predictions[split] = diagnostics
            elif 'prototype_diagnostics' in report or 'prototype_predictions_sha256' in metadata:
                raise ValueError('Missing ProtoNet diagnostics')
            if selected is not None:
                _check_dataset_predictions(predictions[split], selected[split], factorized)
            reports[split] = report
            performance[split] = json.loads((directory / "performance.json").read_text(encoding="utf-8"))
        return EvaluationResult(expected, reports, predictions, True, performance, prototype_predictions or None)
    except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, BadZipFile) as exc:
        raise _existing_error(root) from exc


def evaluate_run(run_dir, dataset_root, evaluations_dir, evaluation_name, *, model, checkpoint="best", device="auto",
                 limit=None, seed=42, cell_budget=None, workers=None):
    """Evaluate or load a named evaluation without accessing the training dataset.

    ``model`` is independent, dual_head, board_context, adaptive_surface_film, or adaptive_surface_proto; ``checkpoint`` is
    best or last. Limits count whole boards per split. Existing destinations
    are reused only if every identity, artifact and completion marker matches.
    """
    _name(evaluation_name, "evaluation name")
    if model not in ARCHITECTURES:
        raise ValueError("Unknown model selection")
    if checkpoint not in ("best", "last"):
        raise ValueError("checkpoint must be best or last")
    select_indices(0, limit, seed)
    run_dir, dataset_root = Path(run_dir).resolve(), Path(dataset_root).resolve()
    checkpoint_path = run_dir / f"{checkpoint}.pt"
    state = read_checkpoint(checkpoint_path)
    if state["kind"] != checkpoint or state["architecture"] != ARCHITECTURES[model]:
        raise ValueError("Checkpoint kind or architecture does not match selection")
    config = TrainingConfig.from_checkpoint(state["config"])
    cell_budget = config.cell_budget if cell_budget is None else cell_budget
    workers = config.workers if workers is None else workers
    if type(cell_budget) is not int or cell_budget <= 0 or type(workers) is not int or workers < 0:
        raise ValueError("cell_budget must be positive and workers must be nonnegative")
    resolved_device = str(select_device(device))
    validation = validate_dataset(dataset_root, level="metadata")
    if not validation["valid"]:
        raise ValueError(f"Evaluation dataset failed metadata validation: {validation['errors']}")
    sources = {split: BoardDataset(dataset_root, split) for split in ("val", "test")}
    selected = {split: IndexedBoards(source, select_indices(len(source), limit, seed))
                for split, source in sources.items()}
    available = [split for split in ("val", "test") if len(selected[split])]
    if not available:
        raise ValueError("Evaluation dataset has no nonempty validation or test split")
    factorized = model != "independent"
    provenance = {
        "version": EVALUATION_VERSION,
        "run_dir": str(run_dir),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": _hash(checkpoint_path),
        "checkpoint_kind": checkpoint,
        "checkpoint_epoch": state["epoch"],
        "run_id": state["run_id"],
        "architecture": state["architecture"],
        "model_config": state["model_config"],
        "labels": state["labels"],
        "preprocessing": state["preprocessing"],
        "training_dataset": state["dataset"],
        "training_extraction_implementation": state.get("extraction_implementation", REFERENCE_EXTRACTOR),
        "evaluation_extraction_implementation": TORCH_EXTRACTOR,
        "evaluation_dataset_root": str(dataset_root),
        "evaluation_dataset": _dataset_identity(dataset_root, sources, selected),
        "available_splits": available,
        "limit": limit,
        "seed": seed,
        "device": resolved_device,
        "cell_budget": cell_budget,
        "workers": workers,
        "implementation_sha256": _implementation(),
    }
    destination = Path(evaluations_dir).resolve() / evaluation_name
    if destination.exists():
        return _read_existing(destination, provenance, factorized, selected)
    image_validation = validate_dataset(dataset_root, level="images")
    if not image_validation["valid"]:
        raise ValueError(f"Evaluation dataset failed image validation: {image_validation['errors']}")
    destination.mkdir(parents=True, exist_ok=False)
    loaded = load_model_from_checkpoint(checkpoint_path, device=resolved_device, expected_spec=config.model_spec)
    reports, predictions, performance, prototype_predictions = {}, {}, {}, {}
    for split in available:
        source = NativeBoardDataset(selected[split], **config.extraction_options)
        loader = make_board_loader(source, cell_budget=cell_budget, workers=workers, seed=seed, shuffle=False)
        collector = PredictionCollector(factorized)
        prototype_collector = PrototypeCollector() if model == 'adaptive_surface_proto' else None
        hook = loaded.model.register_forward_hook(prototype_collector.hook) if prototype_collector else None
        def collect(batch, details):
            collector(batch, details)
            if prototype_collector is not None:
                prototype_collector(batch, details)
        timings = EvaluationTimings()
        try:
            metrics = evaluate_epoch(loaded.model, loader, device=resolved_device, detailed_callback=collect, timings=timings)
        finally:
            if hook is not None:
                hook.remove()
        performance[split] = timings.report()
        report = _epoch_summary(metrics)
        # Resolution buckets can reorder boards. Persist both the board records and
        # their compact cell arrays in the selected inventory's canonical order.
        records = {record.sample_id: record for record in metrics.board_results}
        sample_ids = selected[split].sample_ids
        if len(records) != len(metrics.board_results) or set(records) != set(sample_ids):
            raise ValueError("Evaluation board records differ from selected inventory")
        report["board_results"] = [asdict(records[sample_id]) for sample_id in sample_ids]
        # Normalize tuples in dataclasses to the JSON representation before validating.
        report = json.loads(json.dumps(report, allow_nan=False))
        arrays = order_predictions(collector.arrays(), sample_ids)
        predictions[split] = validate_predictions(arrays, split=split, sample_ids=selected[split].sample_ids,
                                                  factorized=factorized, report=report)
        if prototype_collector is not None:
            diagnostics = prototype_collector.arrays(sample_ids)
            report['prototype_diagnostics'] = summarize_prototype(predictions[split], diagnostics,
                                                                  loaded.model.all_blank_bias.detach().item())
            prototype_predictions[split] = diagnostics
        _check_dataset_predictions(predictions[split], selected[split], factorized)
        directory = destination / split
        directory.mkdir()
        _write_json(directory / "report.json", report)
        _write_json(directory / "performance.json", performance[split])
        _atomic_write(directory / "predictions.npz", lambda stream: np.savez_compressed(stream, **arrays))
        if prototype_collector is not None:
            _atomic_write(directory / 'prototype_predictions.npz', lambda stream: np.savez_compressed(stream, **diagnostics))
        _write_json(directory / "metadata.json", {
            "provenance": provenance,
            "split": split,
            "report_sha256": _hash(directory / "report.json"),
            "predictions_sha256": _hash(directory / "predictions.npz"),
            "performance_sha256": _hash(directory / "performance.json"),
            **({'prototype_predictions_sha256': _hash(directory / 'prototype_predictions.npz')}
               if prototype_collector is not None else {}),
        })
        reports[split] = report
    if _hash(checkpoint_path) != provenance["checkpoint_sha256"] or _dataset_identity(dataset_root, sources, selected) != provenance["evaluation_dataset"]:
        raise ValueError("Checkpoint or evaluation dataset changed during evaluation; preserve this incomplete evaluation")
    _write_json(destination / "complete.json", {"version": EVALUATION_VERSION, "splits": available})
    return EvaluationResult(provenance, reports, predictions, False, performance, prototype_predictions or None)
