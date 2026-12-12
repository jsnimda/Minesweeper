"""Sample RGB cells from fractional lattice slots in an original screenshot."""

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


ExtractionMethod = Literal["fractional", "hybrid"]


@dataclass(frozen=True)
class CellExtraction:
    """Row-major cells, validity, and screenshot-space half-open xyxy rectangles.

    ``images`` has shape (rows, columns, output_height, output_width, 3).
    ``valid`` has shape (rows, columns), and ``source_rectangles`` has shape
    (rows, columns, 4), including the original coordinates of invalid slots.
    With cells supplied, the first two axes collapse to one axis of unique
    requested positions sorted in row-major order. rows and columns still
    describe the original lattice.
    Zero-filled entries where ``valid`` is false are storage only. Exclude them
    from classification, context pooling, and training supervision.
    """

    images: NDArray[np.uint8]
    valid: NDArray[np.bool_]
    source_rectangles: NDArray[np.float64]
    grid_shape: tuple[int, int] | None = None

    @property
    def rows(self) -> int:
        return (self.grid_shape or self.images.shape)[0]

    @property
    def columns(self) -> int:
        return (self.grid_shape or self.images.shape)[1]

    @property
    def output_height(self) -> int:
        return self.images.shape[-3]

    @property
    def output_width(self) -> int:
        return self.images.shape[-2]


def _edges(values: ArrayLike, name: str) -> NDArray[np.float64]:
    try:
        edges = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional array of real coordinates") from exc
    if edges.ndim != 1 or edges.size < 2 or edges.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a one-dimensional array of at least two real coordinates")
    edges = edges.astype(np.float64, copy=False)
    if not np.isfinite(edges).all() or not (edges[1:] > edges[:-1]).all():
        raise ValueError(f"{name} must be finite and strictly increasing")
    return edges


def _axis_weights(
    start: float, end: float, output_length: int, image_length: int,
) -> tuple[slice, NDArray[np.float64]]:
    scale = (end - start) / output_length
    centers = start + (np.arange(output_length) + 0.5) * scale
    radius = max(1.0, scale)

    # Retain only actual source pixel centers that can contribute.
    first = max(0, math.ceil(centers[0] - radius - 0.5))
    stop = min(image_length, math.floor(centers[-1] + radius - 0.5) + 1)
    source_centers = np.arange(first, stop) + 0.5
    distance = np.abs(centers[:, None] - source_centers)
    weights = np.maximum(0.0, 1.0 - distance / radius)
    weights /= weights.sum(axis=1, keepdims=True)
    return slice(first, stop), weights


def _check_method(method: ExtractionMethod) -> None:
    if method not in ("fractional", "hybrid"):
        raise ValueError("extraction_method must be 'fractional' or 'hybrid'")


def _centered_axis_indices(edges, valid, size, image_length):
    """Integer sample indices for valid slots, or None if resampling is needed.

    Keep full-slot validity independent of the integer crop. Use float64 and
    ties-to-even rounding on CPU so both extraction backends agree exactly.
    """
    left, right = edges[:-1][valid], edges[1:][valid]
    pitch = right - left
    # A tiny tolerance avoids rejecting an exact boundary due to float error.
    eps = 1e-9
    if (not 8 <= size <= 32 or np.any(pitch < 8 - eps)
            or np.any(pitch > 32 + eps) or np.any(np.abs(pitch - size) > 0.5 + eps)):
        return None
    starts = np.rint(left + (pitch - size) / 2).astype(np.int64)
    if np.any(starts < 0) or np.any(starts + size > image_length):
        return None
    return starts[:, None] + np.arange(size, dtype=np.int64)


@dataclass(frozen=True)
class _Selection:
    """Validated row-major indices shared by extraction and session updates."""
    indices: tuple[int, ...]

    @classmethod
    def from_cells(cls, cells, rows, columns):
        selected = set()
        try:
            positions = iter(cells)
        except TypeError as exc:
            raise ValueError('cells must be an iterable of (row, column) pairs') from exc
        for cell in positions:
            try:
                row, column = cell
            except (TypeError, ValueError) as exc:
                raise ValueError('cells must contain (row, column) pairs') from exc
            if (not isinstance(row, Integral) or isinstance(row, (bool, np.bool_))
                    or not isinstance(column, Integral) or isinstance(column, (bool, np.bool_))
                    or not 0 <= row < rows or not 0 <= column < columns):
                raise ValueError('cell lies outside the board or is not an integer pair')
            selected.add(int(row) * columns + int(column))
        return cls(tuple(sorted(selected)))


def _geometry(shape, x_edges, y_edges, output_height, output_width, cells):
    if any(not isinstance(n, Integral) or isinstance(n, (bool, np.bool_)) or n <= 0
           for n in (output_height, output_width)):
        raise ValueError("output_height and output_width must be positive integers")
    x, y = _edges(x_edges, "x_edges"), _edges(y_edges, "y_edges")
    height, width = shape[:2]
    rows, columns = len(y) - 1, len(x) - 1
    vx = (x[:-1] >= 0) & (x[1:] <= width)
    vy = (y[:-1] >= 0) & (y[1:] <= height)
    positions = None
    if cells is None:
        rectangles = np.empty((rows, columns, 4), dtype=np.float64)
        rectangles[..., 0], rectangles[..., 2] = x[:-1], x[1:]
        rectangles[..., 1], rectangles[..., 3] = y[:-1, None], y[1:, None]
        valid = vy[:, None] & vx
    else:
        if not isinstance(cells, _Selection):
            cells = _Selection.from_cells(cells, rows, columns)
        r, c = np.divmod(np.asarray(cells.indices, dtype=np.int64), columns)
        rectangles = np.stack((x[c], y[r], x[c + 1], y[r + 1]), axis=1)
        valid = vy[r] & vx[c]
        positions = r[valid], c[valid]
    return x, y, vx, vy, valid, rectangles, positions


def _crop_indices(x, y, vx, vy, positions, output_height, output_width, shape):
    # Hybrid eligibility always uses all valid axes, even for a sparse request.
    xi = _centered_axis_indices(x, vx, output_width, shape[1])
    yi = _centered_axis_indices(y, vy, output_height, shape[0])
    if xi is None or yi is None:
        return None
    if positions is None:
        return yi[:, None, :, None], xi[None, :, None, :]
    r, c = positions
    return yi[vy.cumsum()[r] - 1, :, None], xi[vx.cumsum()[c] - 1, None, :]


def extract_cells(
    image: NDArray[np.uint8],
    x_edges: ArrayLike,
    y_edges: ArrayLike,
    *,
    output_height: int = 32,
    output_width: int = 32,
    extraction_method: ExtractionMethod = "fractional",
    cells=None,
) -> CellExtraction:
    """Extract full lattice slots from a nonempty H × W × 3 uint8 RGB image.

    Supply cells as (row, column) pairs for a packed, deduplicated row-major result.
    Edges are finite, strictly increasing continuous pixel-edge coordinates.
    For a slot axis [start, end), output pixel i samples at
    start + (i + 0.5) * (end - start) / output_length. Source pixel j is
    centered at j + 0.5. Each axis uses a triangular kernel with radius
    max(1, (end - start) / output_length) in source pixels, with zero weight
    at and beyond that radius. This gives bilinear interpolation when
    upsampling and widens the filter for antialiasing on each downsampled axis.
    Integer-aligned slots at matching resolution preserve pixels exactly.

    Kernel support can reach adjacent slots. At the screenshot boundary,
    weights are renormalized over available source pixels, without padding.
    Rectangle validity is independent of filter support: an entire slot must
    be inside the screenshot to be sampled. Values are rounded to nearest
    with ties to even after both axes are filtered.

    Hybrid extraction instead gathers unmodified integer pixels centered on
    each valid slot when both axes are in the 8–32 px range and within half a
    pixel of the requested output size. If any valid slot cannot be cropped
    safely, the entire board uses fractional filtering. Invalid slots remain
    zero-filled; the original continuous rectangles are never changed.
    """
    if (not isinstance(image, np.ndarray) or image.ndim != 3
            or image.shape[2] != 3 or image.dtype != np.uint8
            or not all(image.shape[:2])):
        raise ValueError("image must be a nonempty H × W × 3 uint8 RGB array")
    _check_method(extraction_method)
    x, y, vx, vy, valid, rectangles, positions = _geometry(
        image.shape, x_edges, y_edges, output_height, output_width, cells)
    height, width = image.shape[:2]
    grid_shape = (len(y) - 1, len(x) - 1)
    shape = (*valid.shape, output_height, output_width, 3)
    if extraction_method == "hybrid" and valid.any():
        crop = _crop_indices(x, y, vx, vy, positions, output_height, output_width, image.shape)
        if crop is not None:
            images = image[crop]
            if not valid.all():
                padded = np.zeros(shape, dtype=np.uint8)
                padded[valid] = images.reshape(-1, output_height, output_width, 3)
                images = padded
            return CellExtraction(images, valid, rectangles, grid_shape)
    images = np.zeros(shape, dtype=np.uint8)
    for slot in zip(*np.nonzero(valid)):
        left, top, right, bottom = rectangles[slot]
        xs, x_weights = _axis_weights(left, right, output_width, width)
        ys, y_weights = _axis_weights(top, bottom, output_height, height)
        patch = image[ys, xs]
        vertical = np.einsum("ai,ijc->ajc", y_weights, patch)
        rgb = np.einsum("bj,ajc->abc", x_weights, vertical)
        images[slot] = np.rint(rgb).clip(0, 255).astype(np.uint8)

    return CellExtraction(images, valid, rectangles, grid_shape)
