"""Stable classification targets for canonical visible board annotations."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


# Tuple positions are class indices. Visible indices also match the serialized
# synthetic-scenes CellState IDs. Keep this wire contract free of render imports.
_NUMBERS = ("one", "two", "three", "four", "five", "six", "seven", "eight")
VISIBLE_CLASSES = (
    "revealed_empty", *_NUMBERS, "hidden", "flag", "mine", "exploded_mine",
    "wrong_flag", "question_mark", "flag_on_mine",
)
SURFACE_CLASSES = ("unrevealed", "revealed")
CONTENT_CLASSES = (
    "none", *_NUMBERS, "flag", "question_mark", "mine", "exploded_mine", "wrong_flag", "flag_on_mine",
)
SURFACE_IGNORE_INDEX = -1

_CONTENT_BY_VISIBLE = np.array(
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 9, 11, 12, 13, 10, 14], dtype=np.int8,
)
_SURFACE_BY_VISIBLE = np.array(
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1], dtype=np.int8,
)


def valid_surface_content_pairs() -> tuple[tuple[tuple[int, int], ...], ...]:
    """Valid (surface, content) pairs per visible class, in canonical order.

    An ignored surface denotes an appearance valid on either surface.
    """
    return tuple(
        tuple((s, int(content)) for s in (
            range(len(SURFACE_CLASSES)) if surface == SURFACE_IGNORE_INDEX else (int(surface),)
        ))
        for surface, content in zip(_SURFACE_BY_VISIBLE, _CONTENT_BY_VISIBLE, strict=True)
    )


@dataclass(frozen=True)
class CellTargets:
    """Row-major target arrays, each shaped (rows, columns)."""

    visible: NDArray[np.int8]
    surface: NDArray[np.int8]
    content: NDArray[np.int8]

    @property
    def surface_valid(self) -> NDArray[np.bool_]:
        """Mask of cells with a binary surface target."""
        return self.surface != SURFACE_IGNORE_INDEX


def encode_cell_targets(
    cell_states: ArrayLike, *, opened_surfaces: ArrayLike | None = None,
) -> CellTargets:
    """Convert canonical renderer IDs and optional boolean surface annotations.

    A supplied opened_surfaces mask must agree with the canonical visual
    appearance: standalone flags are covered, while flag-on-mine is opened.
    Without it, the invariant surface mapping supplies the target.
    """
    states = np.asarray(cell_states)
    if (states.ndim != 2 or not states.size or states.dtype.kind not in "iu"
            or np.any(states < 0) or np.any(states >= len(VISIBLE_CLASSES))):
        raise ValueError("cell_states must be a nonempty 2D array of canonical integer IDs 0–15")

    if opened_surfaces is None:
        surface = _SURFACE_BY_VISIBLE[states]
    else:
        opened = np.asarray(opened_surfaces)
        if opened.dtype != np.bool_ or opened.shape != states.shape:
            raise ValueError("opened_surfaces must be a boolean array matching cell_states")
        surface = opened.astype(np.int8)
        if not np.array_equal(surface, _SURFACE_BY_VISIBLE[states]):
            raise ValueError("opened_surfaces must agree with canonical visual states")

    return CellTargets(states.astype(np.int8), surface, _CONTENT_BY_VISIBLE[states])


# Dedicated RGB-only models have their own contract. Complete classifiers
# and board annotations continue to use the original surface/content pairs.
DEDICATED_CONTENT = "dedicated-content-v2"
DEDICATED_CLASSES = ("none", *_NUMBERS, "flag", "question_mark", "mine", "starting_marker",
                     "wrong_flag", "flag_on_mine")
_DEDICATED_BY_VISIBLE = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 9, 11, 11, 13, 10, 14], dtype=np.int8)


def dedicated_targets(visible, markers):
    """Map canonical states and the starting-marker overlay to RGB-only targets."""
    visible = np.asarray(visible)
    markers = np.asarray(markers)
    if (visible.ndim != 2 or not visible.size or visible.dtype.kind not in "iu"
            or np.any(visible < 0) or np.any(visible >= len(VISIBLE_CLASSES))):
        raise ValueError("Invalid canonical cell states")
    if (markers.dtype != np.bool_ or markers.shape != visible.shape
            or np.any(markers & (visible != VISIBLE_CLASSES.index("hidden")))):
        raise ValueError("Invalid starting marker mask")
    targets = _DEDICATED_BY_VISIBLE[visible]
    targets[markers] = DEDICATED_CLASSES.index("starting_marker")
    return targets
