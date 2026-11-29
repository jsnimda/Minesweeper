"""Experimental extractors; the production extractor remains the reference.

The vectorized candidates use compact per-output supports and filter one board
row at a time. They may differ from the reference at rounding boundaries because
floating-point reductions are reordered. MPS uses float32, since it does not
support float64 tensors. These functions are not used by the training pipeline.
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
import torch
from torch import Tensor

from .extraction import CellExtraction, _axis_weights, _edges


def _geometry(shape, x_edges, y_edges, output_height, output_width):
    if any(not isinstance(n, Integral) or isinstance(n, (bool, np.bool_)) or n <= 0
           for n in (output_height, output_width)):
        raise ValueError("output_height and output_width must be positive integers")
    x, y = _edges(x_edges, "x_edges"), _edges(y_edges, "y_edges")
    height, width = shape[:2]
    rows, columns = len(y) - 1, len(x) - 1
    rectangles = np.empty((rows, columns, 4), dtype=np.float64)
    rectangles[..., 0], rectangles[..., 2] = x[:-1], x[1:]
    rectangles[..., 1], rectangles[..., 3] = y[:-1, None], y[1:, None]
    valid_x = (x[:-1] >= 0) & (x[1:] <= width)
    valid_y = (y[:-1] >= 0) & (y[1:] <= height)
    return x, y, valid_x, valid_y, valid_y[:, None] & valid_x, rectangles


def _numpy_image(image):
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or not all(image.shape[:2])):
        raise ValueError("image must be a nonempty H × W × 3 uint8 RGB array")


def extract_cells_shared_weights(image: NDArray[np.uint8], x_edges: ArrayLike,
                                 y_edges: ArrayLike, *, output_height: int = 32,
                                 output_width: int = 32) -> CellExtraction:
    """Reference per-cell filtering with each valid axis interval computed once."""
    _numpy_image(image)
    x, y, vx, vy, valid, rectangles = _geometry(
        image.shape, x_edges, y_edges, output_height, output_width)
    height, width = image.shape[:2]
    images = np.zeros((*valid.shape, output_height, output_width, 3), dtype=np.uint8)
    if not valid.any():
        return CellExtraction(images, valid, rectangles)
    x_weights = {c: _axis_weights(x[c], x[c + 1], output_width, width)
                 for c in np.flatnonzero(vx)}
    y_weights = {r: _axis_weights(y[r], y[r + 1], output_height, height)
                 for r in np.flatnonzero(vy)}
    for row, column in zip(*np.nonzero(valid)):
        xs, xw = x_weights[column]
        ys, yw = y_weights[row]
        vertical = np.einsum("ai,ijc->ajc", yw, image[ys, xs])
        rgb = np.einsum("bj,ajc->abc", xw, vertical)
        images[row, column] = np.rint(rgb).clip(0, 255).astype(np.uint8)
    return CellExtraction(images, valid, rectangles)


def _compact_axis(edges, valid_axis, output_length, image_length):
    """Pack only nonzero local support for each valid slot's output positions."""
    indices, weights = [], []
    for slot in np.flatnonzero(valid_axis):
        source, matrix = _axis_weights(edges[slot], edges[slot + 1], output_length, image_length)
        for weight in matrix:
            nz = np.flatnonzero(weight)
            indices.append(nz + source.start)
            weights.append(weight[nz])
    support = max(map(len, indices), default=0)
    index = np.zeros((len(indices), support), dtype=np.int64)
    packed = np.zeros((len(indices), support), dtype=np.float64)
    for i, (idx, w) in enumerate(zip(indices, weights)):
        index[i, :len(idx)] = idx
        packed[i, :len(w)] = w
    return index, packed


def extract_cells_vectorized(image: NDArray[np.uint8], x_edges: ArrayLike,
                             y_edges: ArrayLike, *, output_height: int = 32,
                             output_width: int = 32) -> CellExtraction:
    """Separable NumPy gather filtering, vectorized over each complete board row."""
    _numpy_image(image)
    x, y, vx, vy, valid, rectangles = _geometry(
        image.shape, x_edges, y_edges, output_height, output_width)
    images = np.zeros((*valid.shape, output_height, output_width, 3), dtype=np.uint8)
    rows, columns = np.flatnonzero(vy), np.flatnonzero(vx)
    if not rows.size or not columns.size:
        return CellExtraction(images, valid, rectangles)
    xi, xw = _compact_axis(x, vx, output_width, image.shape[1])
    yi, yw = _compact_axis(y, vy, output_height, image.shape[0])
    for j, row in enumerate(rows):
        sl = slice(j * output_height, (j + 1) * output_height)
        vertical = np.zeros((output_height, image.shape[1], 3), dtype=np.float64)
        for k in range(yi.shape[1]):
            vertical += image[yi[sl, k]] * yw[sl, k, None, None]
        filtered = np.zeros((output_height, len(xi), 3), dtype=np.float64)
        for k in range(xi.shape[1]):
            filtered += vertical[:, xi[:, k], :] * xw[None, :, k, None]
        cells = np.rint(filtered).clip(0, 255).astype(np.uint8)
        images[row, columns] = cells.reshape(output_height, len(columns), output_width, 3).transpose(1, 0, 2, 3)
    return CellExtraction(images, valid, rectangles)


@dataclass(frozen=True)
class TensorCellExtraction:
    """Experimental result; all fields remain on the image's device.

    Rectangles are float64 except on MPS, where they are float32. The original
    edges remain authoritative when exact float64 rectangle metadata is needed.
    """

    images: Tensor
    valid: Tensor
    source_rectangles: Tensor


def extract_cells_torch(image: Tensor, x_edges: ArrayLike, y_edges: ArrayLike, *,
                        output_height: int = 32, output_width: int = 32) -> TensorCellExtraction:
    """Separable local-support PyTorch gather on CPU, CUDA or MPS.

    The input must already be an HWC uint8 tensor on the desired device. Axis
    weights are computed on CPU from float64 coordinates, then transferred;
    this cost is part of extraction. Outputs never leave the input device.
    """
    if (not isinstance(image, Tensor) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != torch.uint8 or not all(image.shape[:2])):
        raise ValueError("image must be a nonempty H × W × 3 uint8 RGB tensor")
    if image.device.type not in ('cpu', 'cuda', 'mps'):
        raise ValueError("image device must be CPU, CUDA, or MPS")
    x, y, vx, vy, valid, rectangles = _geometry(
        image.shape, x_edges, y_edges, output_height, output_width)
    device = image.device
    dtype = torch.float32 if device.type == 'mps' else torch.float64
    result = torch.zeros((*valid.shape, output_height, output_width, 3), dtype=torch.uint8, device=device)
    valid_tensor = torch.as_tensor(valid, device=device)
    rectangles_tensor = torch.as_tensor(rectangles, dtype=dtype, device=device)
    rows, columns = np.flatnonzero(vy), np.flatnonzero(vx)
    if not rows.size or not columns.size:
        return TensorCellExtraction(result, valid_tensor, rectangles_tensor)
    xi, xw = _compact_axis(x, vx, output_width, image.shape[1])
    yi, yw = _compact_axis(y, vy, output_height, image.shape[0])
    xi = torch.as_tensor(xi, device=device)
    xw = torch.as_tensor(xw, dtype=dtype, device=device)
    yi = torch.as_tensor(yi, device=device)
    yw = torch.as_tensor(yw, dtype=dtype, device=device)
    cols = torch.as_tensor(columns, dtype=torch.long, device=device)
    for j, row in enumerate(rows):
        sl = slice(j * output_height, (j + 1) * output_height)
        vertical = torch.zeros((output_height, image.shape[1], 3), dtype=dtype, device=device)
        for k in range(yi.shape[1]):
            vertical += image[yi[sl, k]].to(dtype) * yw[sl, k, None, None]
        filtered = torch.zeros((output_height, xi.shape[0], 3), dtype=dtype, device=device)
        for k in range(xi.shape[1]):
            filtered += vertical[:, xi[:, k], :] * xw[None, :, k, None]
        cells = filtered.round().clamp(0, 255).to(torch.uint8)
        result[int(row), cols] = cells.reshape(output_height, len(columns), output_width, 3).permute(1, 0, 2, 3)
    return TensorCellExtraction(result, valid_tensor, rectangles_tensor)
