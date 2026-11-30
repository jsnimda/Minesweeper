"""Validated TOML settings for a persisted independent-classifier experiment."""

from dataclasses import asdict, dataclass, fields
import math
from pathlib import Path
import re
import tomllib

from .data.sampler import DEFAULT_CELL_BUDGET, DEFAULT_SEED
from .models import ModelSpec
from .models.architecture import BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE

_MODEL_DEFAULTS = ModelSpec()
SELECTION_METRIC = "validation_mean_loss"
DUAL_SELECTION_METRIC = "validation_visible_nll"


@dataclass(frozen=True)
class TrainingConfig:
    dataset_root: str
    run_dir: str
    architecture: str = _MODEL_DEFAULTS.architecture
    input_channels: int = _MODEL_DEFAULTS.input_channels
    input_height: int = _MODEL_DEFAULTS.input_height
    input_width: int = _MODEL_DEFAULTS.input_width
    embedding_dim: int = _MODEL_DEFAULTS.embedding_dim
    output_taxonomy: str = _MODEL_DEFAULTS.output_taxonomy
    train_split: str = "train"
    validation_split: str = "val"
    extraction_height: int = 32
    extraction_width: int = 32
    cell_budget: int = DEFAULT_CELL_BUDGET
    epochs: int = 50
    patience: int | None = None
    optimizer: str = "adamw"
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    scheduler: str = "none"
    cosine_t_max: int = 50
    cosine_eta_min: float = 1e-5
    precision: str = "fp32"
    seed: int = DEFAULT_SEED
    workers: int = 0
    train_shuffle: bool = True
    validation_shuffle: bool = False
    selection_metric: str | None = None
    device: str | None = None

    def __post_init__(self) -> None:
        spec = self.model_spec
        dual_architecture = self.architecture in (DUAL_HEAD_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE)
        selection = DUAL_SELECTION_METRIC if dual_architecture else SELECTION_METRIC
        if self.selection_metric is None:
            object.__setattr__(self, "selection_metric", selection)
        if self.device is None:
            object.__setattr__(self, "device", "auto" if dual_architecture else "cpu")
        for name, minimum in (("epochs", 1), ("workers", 0), ("cell_budget", 1), ("seed", 0),
                              ("extraction_height", 1), ("extraction_width", 1), ("cosine_t_max", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.seed >= 2**32:
            raise ValueError("seed must be less than 2**32")
        if self.patience is not None and (type(self.patience) is not int or self.patience < 1):
            raise ValueError("patience must be None or a positive integer")
        if (self.extraction_height, self.extraction_width) != (spec.input_height, spec.input_width):
            raise ValueError("Extraction resolution must match the 32×32 model input")
        if (self.train_split, self.validation_split) != ("train", "val"):
            raise ValueError("Training and checkpoint selection require the train and val splits")
        for name, expected in (("optimizer", "adamw"), ("precision", "fp32"),
                               ("selection_metric", selection)):
            if getattr(self, name) != expected:
                raise ValueError(f"{name} must be {expected!r}")
        for name in ("learning_rate", "weight_decay"):
            value = getattr(self, name)
            try:
                valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
            except OverflowError:
                valid = False
            if not valid or (name == "learning_rate" and value == 0):
                raise ValueError(f"Invalid {name}: {value!r}")
        if self.scheduler not in ("none", "cosine"):
            raise ValueError("scheduler must be 'none' or 'cosine'")
        try:
            valid_eta = (type(self.cosine_eta_min) in (int, float)
                         and math.isfinite(self.cosine_eta_min) and self.cosine_eta_min >= 0)
        except OverflowError:
            valid_eta = False
        if not valid_eta or (self.scheduler == "cosine" and self.cosine_eta_min > self.learning_rate):
            raise ValueError("Invalid cosine_eta_min")
        if any(type(value) is not bool for value in (self.train_shuffle, self.validation_shuffle)):
            raise ValueError("Shuffle settings must be booleans")
        if type(self.device) is not str or not re.fullmatch(r"auto|cpu|mps|cuda(?::[0-9]+)?", self.device):
            raise ValueError("device must be auto, cpu, mps, cuda, or cuda:<index>")
        for name in ("dataset_root", "run_dir"):
            value = getattr(self, name)
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"{name} must be a nonempty path")
            object.__setattr__(self, name, str(Path(value).expanduser().resolve()))
        if Path(self.run_dir).is_relative_to(self.dataset_root):
            raise ValueError("run_dir must be outside the dataset directory")

    @property
    def model_spec(self) -> ModelSpec:
        return ModelSpec(**{field.name: getattr(self, field.name) for field in fields(ModelSpec)})

    @property
    def preprocessing(self) -> dict:
        return {
            "extractor": "fractional-lattice-v1",
            "height": self.extraction_height,
            "width": self.extraction_width,
            "source_dtype": "uint8",
            "layout": "NCHW",
            "channel_order": "RGB",
            "tensor_dtype": "float32",
            "divisor": 255,
        }

    def to_dict(self) -> dict:
        """Return JSON-compatible settings, including absolute paths."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "TrainingConfig":
        if not isinstance(values, dict):
            raise ValueError("Training configuration must be a mapping")
        unknown = values.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown training settings: {', '.join(sorted(unknown))}")
        missing = {"dataset_root", "run_dir"} - values.keys()
        if missing:
            raise ValueError(f"Missing training settings: {', '.join(sorted(missing))}")
        return cls(**values)


def load_config(path: str | Path) -> TrainingConfig:
    """Read TOML with relative paths interpreted beside the config file."""
    path = Path(path).expanduser().resolve()
    with path.open("rb") as stream:
        values = tomllib.load(stream)
    for name in ("dataset_root", "run_dir"):
        value = values.get(name)
        if isinstance(value, str) and value.strip():
            values[name] = path.parent / Path(value).expanduser()
    return TrainingConfig.from_dict(values)
