"""Requested sampling policy for complete synthetic boards.

Draw row and column counts independently and uniformly within their selected
inclusive ranges. Choose a final nominal lattice pitch uniformly from the
selected inclusive integer bin. Use the renderer's internal tile-repeat
pitch (including gaps), then a uniform whole-image scale where needed. Use
actual integer raster sizes to transform edge coordinates and check final
pitch on both axes. Raster rounding can differ by axis; this is distinct
from fitting a board by intentional stretching.

Measure actual native and final canvases before allocating them. Reject
infeasible attempts and redraw, with a bounded attempt budget. Report
attempted, rejected and accepted distributions: the accepted mix is
conditioned on feasibility. Traverse categories in their declared constant
order when sampling so reordering JSON keys cannot change a seeded run.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import InitVar, asdict, dataclass, field, fields
import math


SPLITS = ("train", "val", "test")
LEGACY_STYLES = ("classic", "windows7", "microsoft", "google")
STYLES = (*LEGACY_STYLES, "flat", "rounded")
THEMES = {
    "flat": ("default",), "rounded": ("default",),
    "classic": ("default", "blue", "green", "warm"),
    "windows7": ("default", "blue", "green"),
    "microsoft": ("default", "blue", "warm"),
    "google": ("default", "blue", "warm"),
}
STATUSES = ("new", "active", "won", "lost")
TARGET_NUMBERS = {"number_5": 5, "number_6": 6, "number_7": 7, "number_8": 8}
SUPPORTED_APPEARANCE = {"faithful": .50, "moderate": .30, "strong": .20}
PALETTE_RELATIONSHIPS = {"covered_darker": .40, "covered_brighter": .40, "similar_chromatic": .20}
DIGIT_PALETTE_MODES = {"monochrome": .50, "multicolor": .50}
BOARD_RANGES = {
    "beginner": ((9, 9), (9, 9)),
    "intermediate": ((16, 16), (16, 16)),
    "expert": ((16, 16), (30, 30)),
    "random_small": ((5, 12), (5, 12)),
    "random_medium": ((13, 24), (13, 24)),
    "random_large": ((25, 60), (25, 60)),
}
PITCH_BINS = (
    (6, 11, .10), (12, 19, .20), (20, 31, .30),
    (32, 47, .20), (48, 64, .15), (65, 128, .05),
)
PROGRESS_RANGES = {"early": (.01, .20), "middle": (.20, .60), "late": (.60, .95)}
PRESETS = {"smoke": (40, 12, 12), "development": (4000, 500, 500),
           "extended": (20000, 2500, 2500)}


def _probability(value):
    return type(value) in (int, float) and 0 <= value <= 1


def _distribution(values, categories, name):
    if not isinstance(values, Mapping) or set(values) != set(categories):
        raise ValueError(f"{name} must specify exactly {tuple(categories)}")
    if (not all(_probability(value) for value in values.values())
            or not math.isclose(sum(values.values()), 1, rel_tol=0, abs_tol=1e-12)):
        raise ValueError(f"{name} probabilities must be in [0, 1] and sum to one")


def _integer_range(bounds, name):
    if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
            or any(type(value) is not int or value < 1 for value in bounds)
            or bounds[0] > bounds[1]):
        raise ValueError(f"{name} must be an ordered pair of positive integers")


def _fraction_range(bounds, name):
    if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
            or not all(_probability(value) for value in bounds)
            or not 0 < bounds[0] < bounds[1] < 1):
        raise ValueError(f"{name} must be an increasing range strictly inside (0, 1)")


@dataclass(frozen=True)
class SourceLimits:
    """Budget for both intermediate render and final source image dimensions."""

    max_width: int = 4096
    max_height: int = 4096
    max_pixels: int = 12_000_000

    def __post_init__(self):
        if any(type(value) is not int or value < 1
               for value in (self.max_width, self.max_height, self.max_pixels)):
            raise ValueError("source limits must be positive integers")

    def allows(self, width: int, height: int) -> bool:
        """Check measured canvas dimensions, including gaps and any chrome."""
        return (type(width) is int and type(height) is int
                and 0 < width <= self.max_width and 0 < height <= self.max_height
                and width * height <= self.max_pixels)


@dataclass(frozen=True)
class StrongPaletteConfig:
    relationship_weights: dict = field(default_factory=lambda: dict(PALETTE_RELATIONSHIPS))
    digit_mode_weights: dict = field(default_factory=lambda: dict(DIGIT_PALETTE_MODES))
    max_candidates: int = 48

    def __post_init__(self):
        _distribution(self.relationship_weights, PALETTE_RELATIONSHIPS, "relationship_weights")
        _distribution(self.digit_mode_weights, DIGIT_PALETTE_MODES, "digit_mode_weights")
        if type(self.max_candidates) is not int or self.max_candidates < 1:
            raise ValueError("max_candidates must be a positive integer")


@dataclass(frozen=True)
class BoardSamplingConfig:
    """Board sampling settings shared by all presets.

    The target fraction is unconditional. Allocate it across non-new statuses
    with probability fraction / (1 - P(new)), without changing status weights.
    If all boards are new, the only permitted target fraction is zero.
    Active progress uses half-open bins, with the final upper endpoint included.
    Lost progress is sampled separately. Both are renderer request parameters.
    A mine density draw becomes a rounded integer mine count with at least
    one mine and one safe cell. Reject infeasible targeted requests.

    Request markers only on configured active/lost boards. Reject and record
    infeasible counts instead of silently dropping or reducing a request.
    """

    train: int = 40
    val: int = 12
    test: int = 12
    seed: int = 42
    max_attempts_per_sample: int = 30
    limits: SourceLimits = field(default_factory=SourceLimits)
    dimensions: dict = field(default_factory=lambda: dict(BOARD_RANGES))
    board_weights: dict = field(default_factory=lambda: dict(zip(
        BOARD_RANGES, (.20, .20, .20, .15, .20, .05), strict=True,
    )))
    pitch_bins: tuple = PITCH_BINS
    status_weights: dict = field(default_factory=lambda: dict(zip(
        STATUSES, (.05, .60, .10, .25), strict=True,
    )))
    active_progress_ranges: dict = field(default_factory=lambda: dict(PROGRESS_RANGES))
    active_progress_weights: dict = field(default_factory=lambda: dict.fromkeys(PROGRESS_RANGES, 1 / 3))
    lost_progress_range: tuple = (.20, .95)
    mine_density_range: tuple = (.12, .20)
    targeted_fraction: float = .20
    target_weights: dict = field(default_factory=lambda: dict.fromkeys(TARGET_NUMBERS, .25))
    question_mark_probability: dict = field(default_factory=lambda: {"active": .15, "lost": .10})
    question_mark_count_range: tuple = (1, 3)


    def __post_init__(self):
        for item in fields(self):
            object.__setattr__(self, item.name, deepcopy(getattr(self, item.name)))
        if (any(type(n) is not int or n < 0 for n in (self.train, self.val, self.test))
                or not self.train + self.val + self.test):
            raise ValueError("split counts must be nonnegative integers with at least one board")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(self.max_attempts_per_sample) is not int or self.max_attempts_per_sample < 1:
            raise ValueError("max_attempts_per_sample must be a positive integer")
        if not isinstance(self.limits, SourceLimits):
            raise ValueError("limits must be SourceLimits")

        _distribution(self.board_weights, BOARD_RANGES, "board_weights")
        if not isinstance(self.dimensions, Mapping) or set(self.dimensions) != set(BOARD_RANGES):
            raise ValueError("dimensions must specify all board categories")
        for name, axes in self.dimensions.items():
            if not isinstance(axes, (tuple, list)) or len(axes) != 2:
                raise ValueError(f"{name} dimensions must specify row and column ranges")
            for bounds in axes:
                _integer_range(bounds, f"{name} dimensions")
            if not name.startswith("random_") and any(lo != hi for lo, hi in axes):
                raise ValueError(f"{name} dimensions must be fixed")

        if not isinstance(self.pitch_bins, (tuple, list)) or not self.pitch_bins:
            raise ValueError("pitch_bins must be nonempty")
        pitch_weights = {}
        previous_upper = 0
        for index, entry in enumerate(self.pitch_bins):
            if not isinstance(entry, (tuple, list)) or len(entry) != 3:
                raise ValueError("pitch bins must contain lower and upper bounds and a probability")
            lower, upper, pitch_weights[index] = entry
            _integer_range((lower, upper), "pitch bins")
            if lower <= previous_upper:
                raise ValueError("pitch bins must be sorted and disjoint")
            previous_upper = upper
        _distribution(pitch_weights, range(len(self.pitch_bins)), "pitch_bins")

        _distribution(self.status_weights, STATUSES, "status_weights")
        _distribution(self.active_progress_weights, PROGRESS_RANGES, "active_progress_weights")
        if (not isinstance(self.active_progress_ranges, Mapping)
                or set(self.active_progress_ranges) != set(PROGRESS_RANGES)):
            raise ValueError("active_progress_ranges must specify all progress categories")
        previous_upper = 0
        for name in PROGRESS_RANGES:
            bounds = self.active_progress_ranges[name]
            _fraction_range(bounds, name)
            if bounds[0] < previous_upper:
                raise ValueError("active progress ranges must be sorted and disjoint")
            previous_upper = bounds[1]
        _fraction_range(self.lost_progress_range, "lost_progress_range")
        _fraction_range(self.mine_density_range, "mine_density_range")

        if (not _probability(self.targeted_fraction)
                or self.targeted_fraction + self.status_weights["new"] > 1):
            raise ValueError("targeted_fraction must fit within non-new status probability")
        _distribution(self.target_weights, TARGET_NUMBERS, "supported targeted number weights")

        markers = self.question_mark_probability
        if (not isinstance(markers, Mapping) or set(markers) != {"active", "lost"}
                or not all(_probability(value) for value in markers.values())):
            raise ValueError("question mark probabilities must cover active and lost only")
        _integer_range(self.question_mark_count_range, "question mark count range")


    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class LegacySamplingConfig(BoardSamplingConfig):
    """Reader for the four-style schema-v1 snapshot, including pre-strong exports."""
    style_weights: dict = field(default_factory=lambda: dict.fromkeys(LEGACY_STYLES, .25))
    appearance_weights: dict = field(default_factory=lambda: dict(SUPPORTED_APPEARANCE))
    strong_palette: StrongPaletteConfig | None = field(default_factory=StrongPaletteConfig)

    def __post_init__(self):
        super().__post_init__()
        _distribution(self.style_weights, LEGACY_STYLES, "style_weights")
        _distribution(self.appearance_weights, SUPPORTED_APPEARANCE, "appearance_weights")
        if ((self.strong_palette is not None and not isinstance(self.strong_palette, StrongPaletteConfig))
                or (self.strong_palette is None and self.appearance_weights["strong"])):
            raise ValueError("strong appearance requires StrongPaletteConfig")
    @classmethod
    def from_dict(cls, values: dict) -> "LegacySamplingConfig":
        """Read historical policies and legacy schema-v1 zero-strong snapshots."""
        names = {item.name for item in fields(cls)}
        if type(values) is not dict or (set(values) != names and set(values) != names - {"strong_palette"}):
            raise ValueError("sampling config fields must match the complete schema")
        limits = values["limits"]
        if type(limits) is not dict or set(limits) != {item.name for item in fields(SourceLimits)}:
            raise ValueError("limits fields must match SourceLimits")
        palette = None
        if "strong_palette" in values:
            options = values["strong_palette"]
            if type(options) is not dict or set(options) != {item.name for item in fields(StrongPaletteConfig)}:
                raise ValueError("strong_palette fields must match StrongPaletteConfig")
            palette = StrongPaletteConfig(**options)
        return cls(**{**values, "limits": SourceLimits(**limits), "strong_palette": palette})

    def to_dict(self) -> dict:
        """Return a detached snapshot suitable for JSON serialization."""
        snapshot = asdict(self)
        if self.strong_palette is None:
            del snapshot["strong_palette"]
        return snapshot


@dataclass(frozen=True)
class SamplingConfig(BoardSamplingConfig):
    """Task policy plus a detached, fully resolved shared GameAppearance policy."""

    appearance: dict = field(default_factory=dict)
    stored: InitVar[bool] = False

    def __post_init__(self, stored):
        super().__post_init__()
        if stored:
            # Loading supervision requires only the stored policy and numeric labels.
            # Rendering-specific policy validation is repeated at generator entry.
            if not isinstance(self.appearance, dict):
                raise ValueError("Expected stored appearance policy")
            weights = self.appearance.get("board_style_weights")
            if (not isinstance(weights, dict) or not weights or set(weights) - set(STYLES)
                    or any(type(w) not in (float, int) or not math.isfinite(w) or w < 0 for w in weights.values())
                    or not sum(weights.values()) or not isinstance(self.appearance.get("overrides"), dict)):
                raise ValueError("Invalid stored appearance policy")
            policy = deepcopy(self.appearance)
        else:
            from synthetic_scenes.sampling.minesweeper.appearance_sampling import resolve_appearance_policy
            policy = resolve_appearance_policy(self.appearance)
        object.__setattr__(self, "appearance", policy)

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict) or set(values) != {f.name for f in fields(cls)}:
            raise ValueError("sampling config fields must match the complete schema")
        options = deepcopy(values)
        if not isinstance(options["limits"], dict) or set(options["limits"]) != {f.name for f in fields(SourceLimits)}:
            raise ValueError("limits fields must match SourceLimits")
        options["limits"] = SourceLimits(**options["limits"])
        return cls(**options, stored=True)


def preset(name: str, **overrides) -> SamplingConfig:
    """Build a named preset with optional explicit policy or count overrides."""
    if name not in PRESETS:
        raise ValueError(f"unknown dataset preset: {name!r}")
    counts = dict(zip(SPLITS, PRESETS[name], strict=True))
    return SamplingConfig(**(counts | overrides))
