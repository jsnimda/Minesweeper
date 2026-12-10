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
    Zero-filled entries where ``valid`` is false are storage only. Exclude them
    from classification, context pooling, and training supervision.
    """

    images: NDArray[np.uint8]
    valid: NDArray[np.bool_]
    source_rectangles: NDArray[np.float64]

    @property
    def rows(self) -> int:
        return self.images.shape[0]

    @property
    def columns(self) -> int:
        return self.images.shape[1]

    @property
    def output_height(self) -> int:
        return self.images.shape[2]

    @property
    def output_width(self) -> int:
        return self.images.shape[3]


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


def extract_cells(
    image: NDArray[np.uint8],
    x_edges: ArrayLike,
    y_edges: ArrayLike,
    *,
    output_height: int = 32,
    output_width: int = 32,
    extraction_method: ExtractionMethod = "fractional",
) -> CellExtraction:
    """Extract full lattice slots from a nonempty H × W × 3 uint8 RGB image.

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
    if any(not isinstance(size, Integral) or isinstance(size, (bool, np.bool_)) or size <= 0
           for size in (output_height, output_width)):
        raise ValueError("output_height and output_width must be positive integers")
    _check_method(extraction_method)
    output_height, output_width = int(output_height), int(output_width)
    x, y = _edges(x_edges, "x_edges"), _edges(y_edges, "y_edges")
    height, width = image.shape[:2]
    rows, columns = y.size - 1, x.size - 1

    rectangles = np.empty((rows, columns, 4), dtype=np.float64)
    rectangles[..., 0] = x[:-1]
    rectangles[..., 1] = y[:-1, None]
    rectangles[..., 2] = x[1:]
    rectangles[..., 3] = y[1:, None]
    valid_x = (x[:-1] >= 0) & (x[1:] <= width)
    valid_y = (y[:-1] >= 0) & (y[1:] <= height)
    valid = valid_y[:, None] & valid_x
    if extraction_method == "hybrid" and valid.any():
        xi = _centered_axis_indices(x, valid_x, output_width, width)
        yi = _centered_axis_indices(y, valid_y, output_height, height)
        if xi is not None and yi is not None:
            cropped = image[yi[:, None, :, None], xi[None, :, None, :]]
            if valid.all():
                return CellExtraction(cropped, valid, rectangles)
            images = np.zeros((rows, columns, output_height, output_width, 3), dtype=np.uint8)
            images[np.ix_(valid_y, valid_x)] = cropped
            return CellExtraction(images, valid, rectangles)
    images = np.zeros((rows, columns, output_height, output_width, 3), dtype=np.uint8)

    for row, column in zip(*np.nonzero(valid)):
        left, top, right, bottom = rectangles[row, column]
        xs, x_weights = _axis_weights(left, right, output_width, width)
        ys, y_weights = _axis_weights(top, bottom, output_height, height)
        patch = image[ys, xs]
        vertical = np.einsum("ai,ijc->ajc", y_weights, patch)
        rgb = np.einsum("bj,ajc->abc", x_weights, vertical)
        images[row, column] = np.rint(rgb).clip(0, 255).astype(np.uint8)

    return CellExtraction(images, valid, rectangles)
