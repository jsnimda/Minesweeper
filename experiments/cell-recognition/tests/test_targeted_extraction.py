"""Packed sampling must exactly match the same backend at full geometry."""
import numpy as np
import pytest
import torch

from cell_recognition import extract_cells, extract_cells_torch


@pytest.mark.parametrize('backend', ['numpy', 'cpu', 'mps', 'cuda'])
@pytest.mark.parametrize('method, edges', [
    ('hybrid', [-10., 0., 10., 20., 30., 40., 50., 60.]),
    ('hybrid', [0.1, 10.1, 20.1, 31.5, 41.5, 51.5, 61.5]),
    ('fractional', [-2.2, 0.3, 9.7, 21.6, 31.8, 49.1, 68.4, 82.]),
    ('fractional', [0., 4., 8., 12., 16., 20., 24.]),
])
def test_packed_matches_full(backend, method, edges):
    if backend == 'mps' and not torch.backends.mps.is_available() or backend == 'cuda' and not torch.cuda.is_available():
        pytest.skip(f'{backend} unavailable')
    image = np.random.default_rng(9).integers(0, 256, (70, 71, 3), dtype=np.uint8)
    if backend == 'numpy':
        extract = extract_cells
    else:
        extract = extract_cells_torch
        image = torch.tensor(image, device=backend)
    options = dict(output_height=10, output_width=10, extraction_method=method)
    full = extract(image, edges, edges, **options)
    last = len(edges) - 2
    # The second geometry forces board-wide fallback via an unrequested axis.
    for cells in [[], [(0, 0)], [(1, 4), (4, 1), (1, 4), (last, 0), (1, 1)],
                  list(np.ndindex(last + 1, last + 1))]:
        result = extract(image, edges, edges, cells=iter(cells), **options)
        positions = sorted(set(cells))
        assert result.images.shape == (len(positions), 10, 10, 3)
        assert result.valid.shape == (len(positions),)
        assert result.source_rectangles.shape == (len(positions), 4)
        if backend != 'numpy':
            assert result.images.device == result.valid.device == image.device
        for i, pos in enumerate(positions):
            assert result.valid[i] == full.valid[pos]
            np.testing.assert_array_equal(result.source_rectangles[i], full.source_rectangles[pos])
            if backend == 'numpy':
                np.testing.assert_array_equal(result.images[i], full.images[pos])
            else:
                assert torch.equal(result.images[i], full.images[pos])


@pytest.mark.parametrize('method', ['hybrid', 'fractional'])
@pytest.mark.parametrize('backend', ['numpy', 'torch'])
def test_sparse_sampling_reads_only_paired_slots(backend, method):
    # Integer-aligned 10 px slots have no nonzero support in neighboring cells.
    # Reference fractional patches also include a zero-weight boundary pixel.
    edges = np.arange(11) * 10
    cells = [(1, 2), (3, 7), (8, 5), (1, 9)]
    reads = []

    class Array(np.ndarray):
        def __getitem__(self, key):
            reads.append(key)
            return super().__getitem__(key).view(np.ndarray)

    class Tensor(torch.Tensor):
        def __getitem__(self, key):
            reads.append(tuple(axis.numpy() for axis in key))
            return super().__getitem__(key).as_subclass(torch.Tensor)

    raw = np.zeros((100, 100, 3), np.uint8)
    if backend == 'numpy':
        image, extract = raw.view(Array), extract_cells
    else:
        image, extract = torch.from_numpy(raw).as_subclass(Tensor), extract_cells_torch
    packed = extract(image, edges, edges, cells=cells, extraction_method=method, output_height=10, output_width=10)
    assert len(packed.images) == len(cells)
    sampled = np.zeros(raw.shape[:2], dtype=bool)
    allowed = np.zeros_like(sampled)
    margin = int(backend == 'numpy' and method == 'fractional')
    for row, column in cells:
        allowed[row*10-margin:row*10+10+margin, column*10-margin:column*10+10+margin] = True
    for key in reads:
        sampled[key] = True
    assert not np.any(sampled & ~allowed)
    assert sampled.sum() >= len(cells) * 100
    assert len(reads) == (1 if method == 'hybrid' else len(cells) if backend == 'numpy' else 3)
