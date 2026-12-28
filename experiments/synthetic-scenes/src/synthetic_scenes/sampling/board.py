"""Sample board geometry, mines, and logical cell sizes."""
import math

from synthetic_scenes.sampling.constants import board as defaults
from synthetic_scenes.sampling.policies.board import BoardPolicy, eligible_bands
from synthetic_scenes.sampling.utils import choose


def sample_board_count(rng, *, policy: BoardPolicy):
    return choose(rng, policy.board_count_weights)


def sample_dimensions(rng, *, board_count, policy: BoardPolicy, min_dimension=None, max_dimension=None):
    if type(board_count) is not int or board_count not in policy.max_board_dimension_by_count:
        raise ValueError("Board count must have a dimension limit")
    for value in (min_dimension, max_dimension):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("Dimension limits must be positive integers")
    low = max(policy.min_board_dimension, min_dimension or 1)
    high = min(policy.max_board_dimension_by_count[board_count], max_dimension or policy.max_board_dimension_by_count[board_count])
    if low > high or high < 2:
        raise ValueError("No valid board dimensions")
    supported_maximum = max(
        (min(high, item["range"][1]) for item in policy.board_dimension_distribution.values()
         if item["weight"] > 0 and max(2, low, item["range"][0]) <= min(high, item["range"][1])),
        default=0,
    )
    bands = {}
    for (a, b), weight in policy.aspect_ratio_weights.items():
        upper = min(b, supported_maximum / low)
        if a <= upper and weight > 0:
            bands[(a, upper)] = bands.get((a, upper), 0) + weight
    eligible = {name: weight for name, weight in policy.board_size_weights.items() if weight > 0 and (
        bool(bands) if name == "variable" else all(low <= size <= high for size in defaults.STANDARD_BOARD_SIZES[name]))}
    if not eligible:
        raise ValueError("No valid board size outcome")
    branch = choose(rng, eligible)
    if branch != "variable":
        rows, columns = defaults.STANDARD_BOARD_SIZES[branch]
        return {"branch": branch, "rows": rows, "columns": columns, "aspect_ratio": None}
    band = choose(rng, bands)
    ratio = rng.uniform(*band)
    minimum = max(2, math.ceil(low * ratio))
    available = {}
    weights = {}
    for name, item in policy.board_dimension_distribution.items():
        range_low, range_high = item["range"]
        available_low = max(range_low, minimum)
        available_high = min(range_high, high)
        available_count = max(0, available_high - available_low + 1)
        effective_weight = item["weight"] * available_count / (range_high - range_low + 1)
        if effective_weight > 0:
            available[name] = (available_low, available_high)
            weights[name] = effective_weight
    if not weights:
        raise ValueError("No valid board size outcome")
    category = choose(rng, weights)
    longer = rng.randint(*available[category])
    shorter = round(longer / ratio)
    rows, columns = (longer, shorter) if rng.random() < policy.portrait_probability else (shorter, longer)
    return {"branch": branch, "rows": rows, "columns": columns, "aspect_ratio": ratio}


def sample_mine_count(rng, *, rows, columns, branch, policy: BoardPolicy):
    if type(rows) is not int or type(columns) is not int or rows < 1 or columns < 1 or rows * columns < 2:
        raise ValueError("Invalid board dimensions")
    if branch in defaults.STANDARD_BOARD_SIZES:
        if (rows, columns) != defaults.STANDARD_BOARD_SIZES[branch]:
            raise ValueError("Standard branch dimensions do not match")
        if policy.use_standard_mine_counts:
            return defaults.STANDARD_BOARD_MINE_COUNTS[branch]
    elif branch != "variable":
        raise ValueError("Unknown board branch")
    area = rows * columns
    return max(1, min(area - 1, round(area * rng.uniform(*policy.mine_density_range))))


def resolution_cap(rows, columns, *, policy=None):
    if any(type(n) is not int or n < 1 for n in (rows, columns)):
        raise ValueError("Expected positive board dimensions")
    if policy is None:
        policy = BoardPolicy()
    longest = max(rows, columns)
    ranges = sorted((item["range"], name) for name, item in policy.board_dimension_distribution.items())
    for (low, high), name in ranges:
        if low <= longest <= high:
            return policy.resolution_caps[name]
    if longest < ranges[0][0][0]:
        return policy.resolution_caps[ranges[0][1]]
    if longest > ranges[-1][0][1]:
        return policy.resolution_caps[ranges[-1][1]]
    raise ValueError("Board dimension falls between resolution categories")


def sample_native_cell_size(rng, cap, *, policy, lower=None, upper=None):
    """Filter integer bands before drawing, including any zoom feasibility limits."""
    lower = policy.min_native_cell_size if lower is None else lower
    upper = cap if upper is None else upper
    eligible = {}
    bands = eligible_bands(policy.native_cell_size_distribution, policy.min_native_cell_size, cap)
    for (lo, hi), weight in bands.items():
        first = max(lo, lower)
        last = min(hi if hi == cap else hi - 1, upper)
        if first <= last:
            eligible[first, last] = weight
    if not eligible:
        from synthetic_scenes.source_rejection import SourceRejected
        raise SourceRejected("No eligible native cell size within zoom limits", reason="native_legibility")
    return rng.randint(*choose(rng, eligible))


def sample_cell_size(rng, *, policy: BoardPolicy, rows, columns):
    cap = resolution_cap(rows, columns, policy=policy)
    return {"cell_size": sample_native_cell_size(rng, cap, policy=policy)}


def sample_target_pitch(rng, *, policy, rows, columns):
    if not policy.board.target_pitch:
        return None
    board = policy.board
    cap = resolution_cap(rows, columns, policy=board)
    bands = eligible_bands(board.target_pitch_distribution, board.min_target_pitch, cap)
    return rng.uniform(*choose(rng, bands))


def sample_board(rng, *, board_count, policy: BoardPolicy, min_dimension=None, max_dimension=None):
    result = sample_dimensions(rng, board_count=board_count, policy=policy, min_dimension=min_dimension, max_dimension=max_dimension)
    result["mine_count"] = sample_mine_count(rng, rows=result["rows"], columns=result["columns"], branch=result["branch"], policy=policy)
    result.update(sample_cell_size(rng, policy=policy, rows=result["rows"], columns=result["columns"]))
    return result
