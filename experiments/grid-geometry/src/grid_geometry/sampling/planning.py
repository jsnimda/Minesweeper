"""Continuous crop intervals for geometry observation objectives."""
import math


def overlap_interval(board_start, board_end, crop_size, minimum_overlap):
    """Return crop starts with the required overlap, or None when impossible."""
    if (not all(math.isfinite(value) for value in (board_start, board_end, crop_size, minimum_overlap))
            or board_end <= board_start or crop_size <= 0 or minimum_overlap < 0):
        raise ValueError("invalid overlap arguments")
    if minimum_overlap > min(board_end - board_start, crop_size):
        return None
    return (board_start + minimum_overlap - crop_size, board_end - minimum_overlap)


def interior_interval(board_start, board_end, crop_size):
    """Return the interval maximizing overlap with a physical board axis."""
    if board_end <= board_start or crop_size <= 0:
        raise ValueError("invalid board or crop extent")
    return (min(board_start, board_end - crop_size), max(board_start, board_end - crop_size))


def minimize_padding(interval, source_size, crop_size):
    """Restrict a feasible interval to starts with minimum possible padding."""
    low, high = interval
    if (not all(math.isfinite(value) for value in (low, high, source_size, crop_size))
            or low > high or source_size <= 0 or crop_size <= 0):
        raise ValueError("invalid crop interval")
    known_low = min(0.0, source_size - crop_size)
    known_high = max(0.0, source_size - crop_size)
    if high < known_low:
        return (high, high)
    if low > known_high:
        return (low, low)
    return (max(low, known_low), min(high, known_high))


def anchor_interval(board_start, board_end, crop_size, known_start, known_end,
                    pitch, position_range, min_interior_periods, min_exterior_periods,
                    *, leading):
    """Return starts supporting a physical boundary and known exterior evidence."""
    minimum = min_interior_periods * pitch
    exterior = min_exterior_periods * pitch
    start = max(board_start, known_start)
    end = min(board_end, known_end)
    overlap = overlap_interval(start, end, crop_size, minimum) if start < end else None
    if overlap is None:
        return None
    side = board_start if leading else board_end
    if ((leading and side - known_start < exterior)
            or (not leading and known_end - side < exterior)):
        return None
    position_low, position_high = position_range
    low = max(overlap[0], side - position_high * crop_size)
    high = min(overlap[1], side - position_low * crop_size)
    if leading:
        high = min(high, side - exterior)
    else:
        low = max(low, side + exterior - crop_size)
    return (low, high) if low <= high else None
