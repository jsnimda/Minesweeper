"""Configuration for the forthcoming shared-sampler dataset generator."""
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace

from synthetic_scenes.generation_config import (DEFAULT_SEED, DEFAULT_WORKERS, DEFAULT_PNG_COMPRESSION,
    DEFAULT_PROGRESS, default_image_budget, validate_counts_and_seed, validate_workers_and_attempts,
    validate_generation_png, validate_progress, validate_image_budget)
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy
from synthetic_scenes.sampling.policies.board import BoardPolicy
from synthetic_scenes.sampling.policies.gameplay import GameplayPolicy

from synthetic_scenes.sampling.policies.game_ui import GameUIPolicy
from synthetic_scenes.sampling.policies.capture import CapturePolicy
from .pitch import PITCH_BANDS, validate_pitch_policy
from .gameplay_mix import validate_normal_options, validate_random_probability

from .constants import PRESETS, PRESET_SEEDS, SPLITS, SYMBOL_LEGIBILITY_PROBABILITY


def default_sampling_policy() -> SamplingPolicy:
    """Return the cell dataset's overrides of the shared sampling defaults."""
    return SamplingPolicy(
        legibility=LegibilityPolicy(probability=SYMBOL_LEGIBILITY_PROBABILITY),
        board=BoardPolicy(mine_density_range=(.20, .40), use_standard_mine_counts=False,
                          cell_size_distribution={"small": {"weight": 20, "range": (8, 19)},
                              "normal": {"weight": 65, "range": (20, 32)},
                              "large": {"weight": 13, "range": (33, 48)},
                              "extra_large": {"weight": 2, "range": (49, 64)}},
                          cell_size_weights_by_longest_dimension=None, min_effective_cell_size=None),
        game_ui=GameUIPolicy(game_zoom_weights={1.: 1}),
        capture=CapturePolicy(resize_probability=0., jpeg_quality_weights={None: 1}),
        gameplay=GameplayPolicy(
            generation_mode="balanced",
            progress_category_weights={"hidden": 0, "early": 10, "mid": 35, "late": 15, "finished": 40},
            finished_status_weights={"won": 10, "lost": 30},
        ),
    )


@dataclass(frozen=True)
class GenerationConfig:
    train: int = 40
    val: int = 12
    test: int = 12
    seed: int = DEFAULT_SEED
    workers: int = DEFAULT_WORKERS
    png_compression: int = DEFAULT_PNG_COMPRESSION
    max_attempts: int = 30
    progress: bool = DEFAULT_PROGRESS
    standalone_source_budget: dict = field(default_factory=default_image_budget)
    native_probability: float = .5
    pitch_distribution: tuple = PITCH_BANDS
    # The shared sampling policy supplies the balanced branch and common domains.
    sampling: SamplingPolicy = field(default_factory=default_sampling_policy)
    normal_probability: float = .5
    random_probability: float = .5
    normal_gameplay: GameplayPolicy = field(default_factory=GameplayPolicy)
    normal_mine_density_range: tuple = field(default_factory=lambda: BoardPolicy().mine_density_range)
    normal_use_standard_mine_counts: bool = True

    def __post_init__(self):
        validate_counts_and_seed(self.train, self.val, self.test, self.seed)
        validate_workers_and_attempts(self.workers, self.max_attempts)
        validate_generation_png('pillow', self.png_compression)
        validate_progress(self.progress)
        budget = self.standalone_source_budget
        validate_image_budget(budget)
        if not isinstance(self.sampling, SamplingPolicy):
            raise ValueError("sampling must be a SamplingPolicy")
        object.__setattr__(self, "pitch_distribution", validate_pitch_policy(self.native_probability, self.pitch_distribution))
        if (self.sampling.game_ui.game_zoom_weights != {1.: 1} or self.sampling.capture.resize_probability != 0
                or self.sampling.board.cell_size_weights_by_longest_dimension is not None):
            raise ValueError("Pitch generation requires fixed zoom, disabled generic resizing and unconditional source sizes")
        if not isinstance(self.normal_gameplay, GameplayPolicy) or self.normal_gameplay.generation_mode != "normal":
            raise ValueError("normal_gameplay must be a normal GameplayPolicy")
        if self.sampling.gameplay.generation_mode != "balanced":
            raise ValueError("sampling.gameplay must describe the balanced branch")
        object.__setattr__(self, "normal_mine_density_range", validate_normal_options(
            self.normal_probability, self.normal_mine_density_range, self.normal_use_standard_mine_counts))
        validate_random_probability(self.normal_probability, self.random_probability)
        object.__setattr__(self, "normal_gameplay", deepcopy(self.normal_gameplay))
        object.__setattr__(self, "standalone_source_budget", deepcopy(budget))
        object.__setattr__(self, "sampling", deepcopy(self.sampling))

    def to_dict(self):
        return {item.name: (getattr(self, item.name).to_dict() if item.name in ("sampling", "normal_gameplay") else deepcopy(getattr(self, item.name)))
                for item in fields(self)}

    @classmethod
    def from_dict(cls, data):
        values = deepcopy(data)
        values.setdefault("random_probability", 0.)
        values["sampling"] = SamplingPolicy.from_dict(values["sampling"])
        values["normal_gameplay"] = GameplayPolicy.from_dict(values["normal_gameplay"])
        return cls(**values)

    def normal_policy(self) -> SamplingPolicy:
        return replace(self.sampling, gameplay=self.normal_gameplay, board=replace(
            self.sampling.board, mine_density_range=self.normal_mine_density_range,
            use_standard_mine_counts=self.normal_use_standard_mine_counts))

    def sample_policy(self, rng) -> SamplingPolicy:
        """Select one gameplay branch before sampling a complete scene."""
        if self.normal_probability == 0 or (self.normal_probability < 1 and rng.random() >= self.normal_probability):
            return self.sampling
        return self.normal_policy()


def preset(name: str, **overrides) -> GenerationConfig:
    """Build a new-generation configuration for a named dataset size."""
    if name not in PRESETS:
        raise ValueError(f"unknown dataset preset: {name!r}")
    values = dict(zip(SPLITS, PRESETS[name], strict=True)) | {"seed": PRESET_SEEDS[name]} | overrides
    if values["seed"] is None:
        values["seed"] = PRESET_SEEDS[name]
    return GenerationConfig(**values)
