"""Configuration for the forthcoming shared-sampler dataset generator."""
from copy import deepcopy
from dataclasses import dataclass, field, fields

from synthetic_scenes.generation_config import (DEFAULT_SEED, DEFAULT_WORKERS, DEFAULT_PNG_COMPRESSION,
    DEFAULT_PROGRESS, default_image_budget, validate_counts_and_seed, validate_workers_and_attempts,
    validate_generation_png, validate_progress, validate_image_budget)
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.policies.board import BoardPolicy
from synthetic_scenes.sampling.utils import choose, validate_weights
from synthetic_scenes.sampling.policies.game_ui import GameUIPolicy
from synthetic_scenes.sampling.policies.capture import CapturePolicy

from synthetic_scenes.sampling.policies.appearance.policy import AppearancePolicy
from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy

from .constants import GAMEPLAY_MODE_WEIGHTS, PRESETS, PRESET_SEEDS, SPLITS


def default_sampling_policy(policy="extended") -> SamplingPolicy:
    """Return the cell dataset's overrides of the shared sampling defaults."""
    if policy not in ("safe", "extended"):
        raise ValueError("Unknown sampling policy")
    return SamplingPolicy(
        appearance=getattr(AppearancePolicy, policy)(),
        legibility=getattr(LegibilityPolicy, policy)(),
        board=getattr(BoardPolicy, policy)(target_pitch=True, min_effective_cell_size=None),
        game_ui=GameUIPolicy(game_zoom_weights={1.: 1}),
        capture=CapturePolicy(resize_probability=0., jpeg_quality_weights={None: 1}),
    )


@dataclass(frozen=True)
class GenerationConfig:
    """Named policies require an exact match. Explicit custom sampling is unlabeled."""
    train: int = 40
    val: int = 12
    test: int = 12
    seed: int = DEFAULT_SEED
    workers: int = DEFAULT_WORKERS
    png_compression: int = DEFAULT_PNG_COMPRESSION
    max_attempts: int = 30
    progress: bool = DEFAULT_PROGRESS
    standalone_source_budget: dict = field(default_factory=default_image_budget)
    sampling: SamplingPolicy | None = None
    gameplay_mode_weights: dict = field(default_factory=lambda: dict(GAMEPLAY_MODE_WEIGHTS))

    policy: str | None = None

    def __post_init__(self):
        if self.policy not in (None, "safe", "extended"):
            raise ValueError("Unknown sampling policy")
        validate_weights(self.gameplay_mode_weights, set(GAMEPLAY_MODE_WEIGHTS), "gameplay_mode_weights")
        object.__setattr__(self, "gameplay_mode_weights", dict(self.gameplay_mode_weights))
        validate_counts_and_seed(self.train, self.val, self.test, self.seed)
        validate_workers_and_attempts(self.workers, self.max_attempts)
        validate_generation_png('pillow', self.png_compression)
        validate_progress(self.progress)
        budget = self.standalone_source_budget
        validate_image_budget(budget)
        sampling = self.sampling
        if sampling is None:
            sampling = default_sampling_policy(self.policy or "extended")
        elif self.policy is not None and sampling != default_sampling_policy(self.policy):
            raise ValueError(f"Sampling does not match the {self.policy} policy")
        if not isinstance(sampling, SamplingPolicy):
            raise ValueError("sampling must be a SamplingPolicy")
        if sampling.game_ui.game_zoom_weights != {1.: 1} or not sampling.board.target_pitch:
            raise ValueError("Pitch generation requires fixed zoom and target pitch")
        object.__setattr__(self, "standalone_source_budget", deepcopy(budget))
        object.__setattr__(self, "sampling", deepcopy(sampling))

    def to_dict(self):
        return {item.name: (getattr(self, item.name).to_dict() if item.name == "sampling" else deepcopy(getattr(self, item.name)))
                for item in fields(self) if item.name != "policy" or self.policy is not None}

    @classmethod
    def from_dict(cls, data):
        values = deepcopy(data)
        if "gameplay_mode_weights" not in values:
            raise ValueError("Missing gameplay_mode_weights")
        values["sampling"] = SamplingPolicy.from_dict(values["sampling"])
        return cls(**values)

    def sample_mode(self, rng):
        return choose(rng, self.gameplay_mode_weights)


def preset(name: str, *, policy=None, **overrides) -> GenerationConfig:
    """Default to Extended unless the caller supplies sampling without a policy."""
    if name not in PRESETS:
        raise ValueError(f"unknown dataset preset: {name!r}")
    values = dict(zip(SPLITS, PRESETS[name], strict=True)) | {"seed": PRESET_SEEDS[name]} | overrides
    if values["seed"] is None:
        values["seed"] = PRESET_SEEDS[name]
    if policy is None and values.get("sampling") is None:
        policy = "extended"
    return GenerationConfig(policy=policy, **values)
