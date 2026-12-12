"""Device-side fractional lattice extraction using separable PyTorch filtering."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
import torch
from torch import Tensor

from .extraction import ExtractionMethod, _axis_weights, _check_method, _crop_indices, _geometry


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
    index = np.empty((len(indices), support), dtype=np.int64)
    packed = np.zeros((len(indices), support), dtype=np.float64)
    for i, (idx, w) in enumerate(zip(indices, weights)):
        # Zero-weight padding must stay within this sample’s source support.
        index[i, len(idx):] = idx[0]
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
                        extraction_method: ExtractionMethod = "fractional", cells=None) -> TensorCellExtraction:
    """Separable local-support PyTorch gather on CPU, CUDA or MPS.

    Supply cells as (row, column) pairs for a packed, deduplicated row-major result.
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
    x, y, vx, vy, valid, rectangles, positions = _geometry(
        image.shape, x_edges, y_edges, output_height, output_width, cells)
    device = image.device
    dtype = torch.float32 if device.type == 'mps' else torch.float64
    valid_tensor = torch.as_tensor(valid, device=device)
    shape = (*valid.shape, output_height, output_width, 3)
    if extraction_method == "hybrid" and valid.any():
        crop = _crop_indices(x, y, vx, vy, positions, output_height, output_width, image.shape)
        if crop is not None:
            yi, xi = (torch.as_tensor(axis, device=device) for axis in crop)
            images = image[yi, xi]
            if not valid.all():
                padded = torch.zeros(shape, dtype=torch.uint8, device=device)
                slots = torch.as_tensor(np.flatnonzero(valid), device=device)
                padded.view(-1, *shape[-3:])[slots] = images.reshape(-1, *shape[-3:])
                images = padded
            return TensorCellExtraction(images, valid_tensor, rectangles)

    result = torch.zeros(shape, dtype=torch.uint8, device=device)
    if not valid.any():
        return TensorCellExtraction(result, valid_tensor, rectangles)
    if positions is not None:
        # Plan only contributing axes. Keep each row's columns paired below.
        r, c = positions
        vy = np.zeros_like(vy)
        vy[r] = True
        vx = np.zeros_like(vx)
        vx[c] = True
        slots = np.flatnonzero(valid)
    rows, columns = np.flatnonzero(vy), np.flatnonzero(vx)
    xi, xw = _compact_axis(x, vx, output_width, image.shape[1])
    yi, yw = _compact_axis(y, vy, output_height, image.shape[0])
    yi = torch.as_tensor(yi, device=device)
    yw = torch.as_tensor(yw, dtype=dtype, device=device)
    if positions is None:
        indices = torch.as_tensor(xi, device=device)
        weights = torch.as_tensor(xw, dtype=dtype, device=device)
        cols = torch.as_tensor(columns, device=device)
    for j, row in enumerate(rows):
        sl = slice(j * output_height, (j + 1) * output_height)
        if positions is None:
            dest = int(row), cols
            width = image.shape[1]
        else:
            lo, hi = np.searchsorted(r, [row, row + 1])
            dest = torch.as_tensor(slots[lo:hi], device=device)
            offsets = np.searchsorted(columns, c[lo:hi]) * output_width
            samples = (offsets[:, None] + np.arange(output_width)).reshape(-1)
            # A compact source strip avoids filtering the gaps between cells.
            pixels, inverse = np.unique(xi[samples], return_inverse=True)
            source = torch.as_tensor(pixels, device=device)
            width = len(pixels)
            indices = torch.as_tensor(inverse.reshape(len(samples), -1), device=device)
            weights = torch.as_tensor(xw[samples], dtype=dtype, device=device)
        vertical = torch.zeros((output_height, width, 3), dtype=dtype, device=device)
        for k in range(yi.shape[1]):
            patch = image[yi[sl, k]] if positions is None else image[yi[sl, k, None], source]
            vertical += patch.to(dtype) * yw[sl, k, None, None]
        filtered = torch.zeros((output_height, indices.shape[0], 3), dtype=dtype, device=device)
        for k in range(indices.shape[1]):
            filtered += vertical[:, indices[:, k], :] * weights[None, :, k, None]
        values = filtered.round().clamp(0, 255).to(torch.uint8)
        result[dest] = values.reshape(output_height, -1, output_width, 3).permute(1, 0, 2, 3)
    return TensorCellExtraction(result, valid_tensor, rectangles)
