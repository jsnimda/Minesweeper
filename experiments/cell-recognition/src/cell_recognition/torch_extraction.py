"""Device-side fractional lattice extraction using separable PyTorch filtering."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
import torch
from torch import Tensor

from .extraction import ExtractionMethod, _axis_weights, _centered_axis_indices, _check_method, _edges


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



@dataclass(frozen=True)
class TensorCellExtraction:
    """Cell pixels and validity stay on device; rectangles retain CPU float64 precision."""

    images: Tensor
    valid: Tensor
    source_rectangles: NDArray[np.float64]


def extract_cells_torch(image: Tensor, x_edges: ArrayLike, y_edges: ArrayLike, *,
                        output_height: int = 32, output_width: int = 32,
                        extraction_method: ExtractionMethod = "fractional") -> TensorCellExtraction:
    """Separable local-support PyTorch gather on CPU, CUDA or MPS.

    The input must already be an HWC uint8 tensor on the desired device. Axis
    weights are computed on CPU from float64 coordinates, then transferred;
    this cost is part of extraction. Pixels and masks remain on the input
    device, while source rectangles remain authoritative CPU float64 arrays.
    Hybrid mode shares the reference centered integer crop planning and falls
    back to filtering under the same conditions.
    """
    if (not isinstance(image, Tensor) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != torch.uint8 or not all(image.shape[:2])):
        raise ValueError("image must be a nonempty H × W × 3 uint8 RGB tensor")
    if image.device.type not in ('cpu', 'cuda', 'mps'):
        raise ValueError("image device must be CPU, CUDA, or MPS")
    _check_method(extraction_method)
    x, y, vx, vy, valid, rectangles = _geometry(
        image.shape, x_edges, y_edges, output_height, output_width)
    device = image.device
    dtype = torch.float32 if device.type == 'mps' else torch.float64
    valid_tensor = torch.as_tensor(valid, device=device)
    rectangles_tensor = rectangles
    rows, columns = np.flatnonzero(vy), np.flatnonzero(vx)
    if extraction_method == "hybrid" and rows.size and columns.size:
        xi = _centered_axis_indices(x, vx, output_width, image.shape[1])
        yi = _centered_axis_indices(y, vy, output_height, image.shape[0])
        if xi is not None and yi is not None:
            xi = torch.as_tensor(xi, device=device)
            yi = torch.as_tensor(yi, device=device)
            cropped = image[yi[:, None, :, None], xi[None, :, None, :]]
            if valid.all():
                return TensorCellExtraction(cropped, valid_tensor, rectangles)
            result = torch.zeros((*valid.shape, output_height, output_width, 3), dtype=torch.uint8, device=device)
            result[torch.as_tensor(rows, device=device)[:, None],
                   torch.as_tensor(columns, device=device)[None, :]] = cropped
            return TensorCellExtraction(result, valid_tensor, rectangles)
    result = torch.zeros((*valid.shape, output_height, output_width, 3), dtype=torch.uint8, device=device)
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
