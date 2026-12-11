"""Validated settings for a numeric recognition training run."""

from dataclasses import asdict, dataclass, fields
import math
from pathlib import Path
import re
import tomllib

from .models import NUMERIC_CTC_ARCHITECTURE


@dataclass(frozen=True)
class TrainingConfig:
    dataset_root: str
    run_dir: str
    architecture: str = NUMERIC_CTC_ARCHITECTURE
    train_split: str = "train"
    validation_split: str = "val"
    epochs: int = 100
    batch_size: int = 128
    patience: int | None = 20
    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    scheduler: str = "cosine"
    min_learning_rate: float = 1e-5
    warmup_fraction: float = .01
    warmup_start_factor: float = .1
    gradient_clip_norm: float = 1.
    precision: str = "fp32"
    seed: int = 42
    workers: int = 0
    train_shuffle: bool = True
    validation_shuffle: bool = False
    device: str = "auto"
    selection_metric: str = "validation_sequence_accuracy"

    def __post_init__(self) -> None:
        for name, minimum in (("epochs", 1), ("batch_size", 1), ("workers", 0), ("seed", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.seed >= 2**32:
            raise ValueError("seed must be less than 2**32")
        if self.patience is not None and (type(self.patience) is not int or self.patience < 1):
            raise ValueError("patience must be None or a positive integer")
        for name in ("learning_rate", "weight_decay", "min_learning_rate", "warmup_fraction",
                     "warmup_start_factor", "gradient_clip_norm"):
            value = getattr(self, name)
            try:
                valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError(f"Invalid {name}: {value!r}")
        if self.learning_rate <= 0 or self.gradient_clip_norm <= 0:
            raise ValueError("learning_rate and gradient_clip_norm must be positive")
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate cannot exceed learning_rate")
        if not 0 <= self.warmup_fraction < 1 or not 0 < self.warmup_start_factor <= 1:
            raise ValueError("Invalid warmup fraction or start factor")
        if self.scheduler not in ("none", "cosine"):
            raise ValueError("scheduler must be 'none' or 'cosine'")
        # A disabled scheduler means a constant learning rate, not warmup only.
        if self.scheduler == "none" and self.warmup_fraction != 0:
            raise ValueError("Set warmup_fraction=0 when disabling the scheduler")
        for name, expected in (("architecture", NUMERIC_CTC_ARCHITECTURE), ("optimizer", "adamw"),
                               ("precision", "fp32"), ("selection_metric", "validation_sequence_accuracy")):
            if getattr(self, name) != expected:
                raise ValueError(f"{name} must be {expected!r}")
        if (self.train_split, self.validation_split) != ("train", "val"):
            raise ValueError("Training and checkpoint selection require train and val splits")
        if any(type(value) is not bool for value in (self.train_shuffle, self.validation_shuffle)):
            raise ValueError("Shuffle settings must be booleans")
        if not isinstance(self.device, str) or not re.fullmatch(r"auto|cpu|mps|cuda(?::[0-9]+)?", self.device):
            raise ValueError("device must be auto, cpu, mps, cuda, or cuda:<index>")
        for name in ("dataset_root", "run_dir"):
            value = getattr(self, name)
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"{name} must be a nonempty path")
            object.__setattr__(self, name, str(Path(value).expanduser().resolve()))
        if Path(self.run_dir).is_relative_to(self.dataset_root):
            raise ValueError("run_dir must be outside the dataset directory")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "TrainingConfig":
        if not isinstance(values, dict):
            raise ValueError("Training configuration must be a mapping")
        unknown = values.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown training settings: {', '.join(sorted(unknown))}")
        if not {"dataset_root", "run_dir"} <= values.keys():
            raise ValueError("Training requires dataset_root and run_dir")
        return cls(**values)


def preset(name: str, dataset_root: str | Path, run_dir: str | Path, **overrides) -> TrainingConfig:
    profiles = {"smoke": {"epochs": 2, "batch_size": 32, "patience": None},
                "development": {"epochs": 100, "batch_size": 128, "patience": 20}}
    if name not in profiles:
        raise ValueError(f"Unknown training preset: {name!r}")
    return TrainingConfig(dataset_root, run_dir, **(profiles[name] | overrides))


def load_config(path: str | Path) -> TrainingConfig:
    """Read TOML; resolve relative paths beside the configuration file."""
    path = Path(path).expanduser().resolve()
    with path.open("rb") as stream:
        values = tomllib.load(stream)
    for name in ("dataset_root", "run_dir"):
        value = values.get(name)
        if isinstance(value, str) and value.strip():
            values[name] = path.parent / Path(value).expanduser()
    return TrainingConfig.from_dict(values)
