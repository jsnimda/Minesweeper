"""Validated TOML settings for a persisted independent-classifier experiment."""

from dataclasses import InitVar, asdict, dataclass, fields
import math
from pathlib import Path
import re
import tomllib

from .data.sampler import DEFAULT_CELL_BUDGET, DEFAULT_SEED
from .models import ModelSpec
from .models.adaptive_encoder import AdaptiveCellEncoder
from .models.architecture import BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE, ADAPTIVE_SURFACE_PROTO_ARCHITECTURE
from .prototype_losses import PrototypeLossWeights
from .prototype_training import CurriculumConfig

_MODEL_DEFAULTS = ModelSpec()
ACCURACY_SELECTION_METRIC = "validation_visible_accuracy"
SELECTION_METRIC = "validation_mean_loss"  # Historical independent runs.
DUAL_SELECTION_METRIC = "validation_visible_nll"  # Historical factorized runs.


@dataclass(frozen=True)
class TrainingConfig:
    dataset_root: str
    run_dir: str
    architecture: str = _MODEL_DEFAULTS.architecture
    input_channels: int = _MODEL_DEFAULTS.input_channels
    input_height: int | None = None
    input_width: int | None = None
    embedding_dim: int | None = None
    output_taxonomy: str = _MODEL_DEFAULTS.output_taxonomy
    train_split: str = "train"
    validation_split: str = "val"
    extraction_height: int | None = None
    extraction_width: int | None = None
    extraction_method: str | None = None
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
    context_aggregation: str = "mean_std"
    prototype: dict | None = None
    _resolve_paths: InitVar[bool] = True

    def __post_init__(self, _resolve_paths: bool) -> None:
        spec = self.model_spec
        if self.context_aggregation not in ("mean_std", "min_max"):
            raise ValueError("Invalid context_aggregation")
        if self.architecture == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE:
            defaults = {"weights": asdict(PrototypeLossWeights()), "curriculum": asdict(CurriculumConfig()),
                        "max_pairs_per_board": 128, "metric_margin": 1.0,
                        "supervision_strategy": "sampled_pairs", "reference_policy": "all",
                        "consistency_weight": 1.0}
            supplied = self.prototype if self.prototype is not None else {}
            if not isinstance(supplied, dict) or supplied.keys() - defaults.keys():
                raise ValueError("Invalid prototype settings")
            resolved = defaults.copy()
            for name in ("weights", "curriculum"):
                value = supplied.get(name, {})
                if not isinstance(value, dict) or value.keys() - defaults[name].keys():
                    raise ValueError(f"Invalid prototype {name} settings")
                resolved[name] = defaults[name] | value
            resolved.update({k: v for k, v in supplied.items() if k not in ("weights", "curriculum")})
            for name, value in resolved["weights"].items():
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid prototype weight {name}")
            if any(type(value) not in (int, float) or not math.isfinite(value)
                   for value in resolved["curriculum"].values()):
                raise ValueError("Invalid prototype curriculum settings")
            try:
                CurriculumConfig(**resolved["curriculum"])
            except (TypeError, ValueError) as exc:
                raise ValueError("Invalid prototype curriculum settings") from exc
            if type(resolved["max_pairs_per_board"]) is not int or resolved["max_pairs_per_board"] < 0:
                raise ValueError("Invalid prototype max_pairs_per_board")
            margin = resolved["metric_margin"]
            if type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0:
                raise ValueError("Invalid prototype metric_margin")
            strategy = resolved["supervision_strategy"]
            if strategy not in ("sampled_pairs", "direct_prototypes"):
                raise ValueError("Invalid prototype supervision_strategy")
            if resolved["reference_policy"] != "all":
                raise ValueError("Invalid prototype reference_policy")
            consistency = resolved["consistency_weight"]
            if type(consistency) not in (int, float) or not math.isfinite(consistency) or consistency < 0:
                raise ValueError("Invalid prototype consistency_weight")
            if strategy == "direct_prototypes" and (resolved["weights"]["metric"] != 0 or resolved["max_pairs_per_board"] != 0 or margin != 1.0):
                raise ValueError("Direct prototype supervision requires zero metric weight and max_pairs_per_board, and the default metric_margin")
            if strategy == "sampled_pairs" and consistency != 1.0:
                raise ValueError("Direct prototype settings require direct_prototypes supervision")
            object.__setattr__(self, "prototype", resolved)
        elif self.prototype is not None:
            raise ValueError("Prototype settings require the ProtoNet architecture")
        for name in ("input_height", "input_width", "embedding_dim"):
            object.__setattr__(self, name, getattr(spec, name))
        dual_architecture = spec.is_adaptive or self.architecture in (DUAL_HEAD_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE)
        if self.extraction_method is None:
            object.__setattr__(self, "extraction_method", "hybrid" if spec.is_adaptive else "fractional")
        if spec.is_adaptive:
            if self.extraction_height is not None or self.extraction_width is not None:
                raise ValueError("Adaptive extraction does not accept fixed extraction dimensions")
            if self.extraction_method not in ("hybrid", "fractional"):
                raise ValueError("Adaptive extraction_method must be hybrid or fractional")
        else:
            for name in ("extraction_height", "extraction_width"):
                if getattr(self, name) is None:
                    object.__setattr__(self, name, 32)
            if self.extraction_method != "fractional":
                raise ValueError("Fixed-resolution models require fractional extraction_method")
            if (any(type(value) is not int for value in (self.extraction_height, self.extraction_width))
                    or (self.extraction_height, self.extraction_width) != (spec.input_height, spec.input_width)):
                raise ValueError("Extraction resolution must match the 32×32 model input")
        selection = DUAL_SELECTION_METRIC if dual_architecture else SELECTION_METRIC
        if self.selection_metric is None:
            object.__setattr__(self, "selection_metric", ACCURACY_SELECTION_METRIC)
        if self.device is None:
            object.__setattr__(self, "device", "auto" if dual_architecture else "cpu")
        _validate_training_limits(self)
        if self.patience is not None and (type(self.patience) is not int or self.patience < 1):
            raise ValueError("patience must be None or a positive integer")
        _validate_splits(self)
        if self.selection_metric not in (ACCURACY_SELECTION_METRIC, selection):
            raise ValueError(f"selection_metric must be {ACCURACY_SELECTION_METRIC!r} or {selection!r}")
        _validate_training_settings(self, _resolve_paths)

    @property
    def model_spec(self) -> ModelSpec:
        return ModelSpec(**{field.name: getattr(self, field.name) for field in fields(ModelSpec)})

    @property
    def extraction_mode(self) -> str:
        return "adaptive" if self.model_spec.is_adaptive else "fixed"

    @property
    def extraction_options(self) -> dict:
        """Resolved dataset adapter settings shared by training and evaluation."""
        return {"extraction_mode": self.extraction_mode, "extraction_method": self.extraction_method,
                "output_height": self.extraction_height, "output_width": self.extraction_width}

    @property
    def preprocessing(self) -> dict:
        contract = {
            "extractor": "fractional-lattice-v1",
            "height": self.extraction_height,
            "width": self.extraction_width,
            "source_dtype": "uint8",
            "layout": "NCHW",
            "channel_order": "RGB",
            "tensor_dtype": "float32",
            "divisor": 255,
        }
        if self.model_spec.is_adaptive:
            contract.update(extractor="adaptive-lattice-v1", extraction_method=self.extraction_method,
                            min_size=AdaptiveCellEncoder.min_input_size, max_size=AdaptiveCellEncoder.max_input_size,
                            size_policy="rounded-mean-pitch-square-v1")
        return contract

    def to_dict(self) -> dict:
        """Return JSON-compatible settings, preserving the configured paths."""
        result = asdict(self)
        if self.prototype is None:
            result.pop("prototype")
        return result

    @classmethod
    def from_dict(cls, values: dict, *, _resolve_paths: bool = True) -> "TrainingConfig":
        if not isinstance(values, dict):
            raise ValueError("Training configuration must be a mapping")
        unknown = values.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown training settings: {', '.join(sorted(unknown))}")
        missing = {"dataset_root", "run_dir"} - values.keys()
        if missing:
            raise ValueError(f"Missing training settings: {', '.join(sorted(missing))}")
        return cls(**values, _resolve_paths=_resolve_paths)

    @classmethod
    def from_checkpoint(cls, values: dict) -> "TrainingConfig":
        """Validate saved settings without interpreting training paths on this host."""
        if isinstance(values, dict):
            for name in ("dataset_root", "run_dir"):
                if name in values and (not isinstance(values[name], str) or not values[name].strip()):
                    raise ValueError(f"{name} must be a nonempty path string")
        if isinstance(values, dict) and isinstance(values.get("prototype"), dict):
            values = dict(values)
            prototype = dict(values["prototype"])
            if "reference_policy" not in prototype:
                limit = prototype.pop("reference_limit", 32)
                if type(limit) is not int or not 1 <= limit <= 32:
                    raise ValueError("Invalid historical prototype reference_limit")
                prototype["reference_policy"] = "all"
            values["prototype"] = prototype
        return cls.from_dict(values, _resolve_paths=False)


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


def _validate_training_limits(self):
    for name, minimum in (("epochs", 1), ("workers", 0), ("cell_budget", 1), ("seed", 0),
                          ("cosine_t_max", 1)):
        value = getattr(self, name)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if self.seed >= 2**32:
        raise ValueError("seed must be less than 2**32")


def _validate_splits(self):
    if (self.train_split, self.validation_split) != ("train", "val"):
        raise ValueError("Training and checkpoint selection require the train and val splits")


def _validate_training_settings(self, _resolve_paths):
    for name, expected in (("optimizer", "adamw"), ("precision", "fp32")):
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
        if _resolve_paths:
            object.__setattr__(self, name, str(Path(value).expanduser().resolve()))
    if _resolve_paths and Path(self.run_dir).is_relative_to(self.dataset_root):
        raise ValueError("run_dir must be outside the dataset directory")
