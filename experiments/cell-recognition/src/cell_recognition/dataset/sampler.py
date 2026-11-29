"""Deterministic requests and canvas preflight for complete synthetic boards."""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from math import nextafter
from random import Random

from synthetic_scenes.minesweeper.geometry import cell_gap, measure_grid
from synthetic_scenes.minesweeper.renderer import DIGIT_COLORS, STYLE_PALETTES

from .palette_sampler import StrongPalette, choose_relationship
from .sampling_config import (
    BOARD_RANGES, PROGRESS_RANGES, SPLITS, STATUSES, STYLES,
    SUPPORTED_APPEARANCE, TARGET_NUMBERS, THEMES, SamplingConfig,
)


class RejectedAttempt(ValueError):
    """A feasible dataset may still contain draws that the sampler must retry."""

    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason


@dataclass(frozen=True)
class BoardRequest:
    sample_seed: int
    game_seed: int
    scene_seed: int
    appearance_seed: int
    board_category: str
    rows: int
    columns: int
    pitch_bin: int
    requested_pitch: int
    status: str
    progress_category: str | None
    requested_progress: float
    mine_count: int
    elapsed_seconds: int
    style: str
    appearance_policy: str
    target_category: str | None
    requested_question_marks: int
    palette_relationship: str | None = None


@dataclass(frozen=True)
class RenderPlan:
    cell_size: int
    native_size: tuple[int, int]
    final_size: tuple[int, int]
    final_pitch: tuple[float, float]


def _choice(rng, keys, weights):
    return rng.choices(tuple(keys), weights=[weights[key] for key in keys], k=1)[0]


def sample_request(config: SamplingConfig, split: str, index: int, attempt: int) -> BoardRequest:
    """Draw a fresh request for a zero-based split index and attempt.

    Each observation has a stable seed. A retry redraws the entire tuple
    from an independent attempt stream. Game, scene and appearance get their
    own seeds, and draw order does not depend on mapping insertion order.
    """
    if (split not in SPLITS or type(index) is not int or index < 0
            or type(attempt) is not int or attempt < 0):
        raise ValueError("expected a valid split and nonnegative integer index and attempt")
    sample_seed = Random(f"cell-recognition:{config.seed}:{split}:{index}").getrandbits(64)
    rng = Random(f"attempt:{sample_seed}:{attempt}")
    game_seed, scene_seed, appearance_seed = (rng.getrandbits(64) for _ in range(3))
    category = _choice(rng, BOARD_RANGES, config.board_weights)
    row_range, column_range = config.dimensions[category]
    rows, columns = rng.randint(*row_range), rng.randint(*column_range)
    pitch_bin = rng.choices(range(len(config.pitch_bins)),
                           weights=[entry[2] for entry in config.pitch_bins], k=1)[0]
    lower, upper, _ = config.pitch_bins[pitch_bin]
    pitch = rng.randint(lower, upper)
    status = _choice(rng, STATUSES, config.status_weights)
    progress_category = None
    progress = 0.0
    if status == "active":
        progress_category = _choice(rng, PROGRESS_RANGES, config.active_progress_weights)
        lo, hi = config.active_progress_ranges[progress_category]
        progress = lo + (hi - lo) * rng.random()
        # Floating-point rounding can hit a half-open upper endpoint.
        if progress == hi and progress_category != "late":
            progress = nextafter(hi, lo)
    elif status == "lost":
        progress = rng.uniform(*config.lost_progress_range)
    elif status == "won":
        progress = 1.0

    area = rows * columns
    mine_count = max(1, min(area - 1, round(area * rng.uniform(*config.mine_density_range))))
    elapsed = 0 if status == "new" else rng.randint(1, 999)
    style = _choice(rng, STYLES, config.style_weights)
    appearance = _choice(rng, SUPPORTED_APPEARANCE, config.appearance_weights)
    relationship = choose_relationship(appearance_seed, config.strong_palette) if appearance == "strong" else None
    target = None
    if status != "new" and rng.random() < config.targeted_fraction / (1 - config.status_weights["new"]):
        target = _choice(rng, TARGET_NUMBERS, config.target_weights)
    marker_count = 0
    if status in config.question_mark_probability and rng.random() < config.question_mark_probability[status]:
        marker_count = rng.randint(*config.question_mark_count_range)
    return BoardRequest(
        sample_seed=sample_seed, game_seed=game_seed, scene_seed=scene_seed,
        appearance_seed=appearance_seed, board_category=category, rows=rows, columns=columns,
        pitch_bin=pitch_bin, requested_pitch=pitch, status=status, progress_category=progress_category,
        requested_progress=progress, mine_count=mine_count, elapsed_seconds=elapsed, style=style,
        appearance_policy=appearance, target_category=target, requested_question_marks=marker_count,
        palette_relationship=relationship,
    )


def plan_render(request: BoardRequest, config: SamplingConfig) -> RenderPlan:
    """Measure both canvases before any raster or game-state allocation."""
    rows, columns = request.rows, request.columns
    area = rows * columns
    if not 0 < request.mine_count < area:
        raise RejectedAttempt("mine_count", "Board needs at least one mine and one safe cell")
    if request.status == "active" and area - request.mine_count == 1:
        raise RejectedAttempt("active_progress", "Active board needs more than one safe cell")
    if request.target_category is not None and request.mine_count < TARGET_NUMBERS[request.target_category]:
        raise RejectedAttempt("target_infeasible", "Mine count is below the requested number")
    max_covered = area - request.mine_count if request.status == "lost" else area
    if request.requested_question_marks > max_covered:
        raise RejectedAttempt("question_marks_infeasible", "Marker count exceeds the maximum eligible cells")

    nominal = request.requested_pitch
    # Choose the smallest supported integer tile whose repeat pitch is at
    # least nominal. Microsoft gaps can make some integer pitches unreachable.
    def pitch(tile_size):
        return tile_size + cell_gap(request.style, tile_size)

    high = min(max(8, nominal), config.limits.max_width, config.limits.max_height)
    if high < 8 or pitch(high) < nominal:
        raise RejectedAttempt("native_budget", "Source limits cannot accommodate the required native tile size")
    cell_size = 8 + bisect_left(range(8, high + 1), nominal, key=pitch)
    native_pitch = pitch(cell_size)
    native_size = measure_grid(rows, columns, request.style, cell_size)
    if not config.limits.allows(*native_size):
        raise RejectedAttempt("native_budget", f"Measured native canvas {native_size} exceeds source limits")
    final_size = tuple(round(Fraction(axis * nominal, native_pitch)) for axis in native_size)
    if not config.limits.allows(*final_size):
        raise RejectedAttempt("final_budget", f"Rounded final canvas {final_size} exceeds source limits")
    final_pitch = tuple(native_pitch * (final / native)
                        for final, native in zip(final_size, native_size, strict=True))
    lo, hi, _ = config.pitch_bins[request.pitch_bin]
    if not all(lo <= value <= hi for value in final_pitch):
        raise RejectedAttempt("final_pitch_bin", f"Rounded final pitches {final_pitch} fall outside [{lo}, {hi}]")
    return RenderPlan(cell_size, native_size, final_size, final_pitch)


def render_appearance(request: BoardRequest, plan: RenderPlan, *, palette: StrongPalette | None = None) -> dict:
    """Resolve supported board-wide appearance parameters from their own seed."""
    rng = Random(request.appearance_seed)
    appearance = {
        "style": request.style, "theme": rng.choice(THEMES[request.style]),
        "cell_size": plan.cell_size, "zoom": 1.0,
    }
    if request.appearance_policy in ("moderate", "strong"):
        appearance.update(font_family=rng.choice(("Arial", "Tahoma", "Verdana")),
                          font_scale=rng.uniform(.64, .80), bold=rng.random() < .85)
        if request.style == "google":
            appearance["boundary_ratio"] = rng.choice((0., .06, .08, .10))
        if request.style == "windows7":
            appearance["mine_variant"] = rng.choice(("classic", "flower"))
        if request.appearance_policy == "moderate" and rng.random() < .5:
            base_digits = STYLE_PALETTES.get(request.style, DIGIT_COLORS)
            shade = rng.uniform(.85, .98)
            appearance["digit_palette"] = [
                "#" + bytes(round(channel * shade) for channel in bytes.fromhex(color[1:])).hex()
                for color in base_digits
            ]
    if request.appearance_policy == "strong":
        if palette is None or palette.provenance["requested_relationship"] != request.palette_relationship:
            raise ValueError("strong render requires a sampled palette for the requested relationship")
        appearance.update(palette_override=palette.override, digit_palette=list(palette.digit_palette))
    return appearance
