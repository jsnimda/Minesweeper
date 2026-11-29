"""Compare experimental implementations with the unchanged production reference."""

import numpy as np
import pytest
import torch

from cell_recognition.extraction import extract_cells
from cell_recognition.extraction_candidates import (
    extract_cells_shared_weights, extract_cells_vectorized, extract_cells_torch,
)


CASES = [
    ([0, 4, 8], [0, 3, 6], 3, 4),                 # integer, exact pixels
    ([0, 1.25, 8], [0, 2.75, 6], 7, 9),         # fractional, up and mixed
    ([0, 3.2, 8], [0, 2.3, 6], 1, 1),          # antialiased downsample
    ([-2, 0, 2.4, 8, 10], [-1, 0, 5, 6, 7], 4, 2),  # edges and invalid slots
    ([-4, -1], [-4, -1], 2, 2),                # entirely invalid
]


@pytest.mark.parametrize('x,y,oh,ow', CASES)
def test_numpy_candidates_against_reference(x, y, oh, ow):
    image = np.random.default_rng(382).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    reference = extract_cells(image, x, y, output_height=oh, output_width=ow)
    shared = extract_cells_shared_weights(image, x, y, output_height=oh, output_width=ow)
    vector = extract_cells_vectorized(image, x, y, output_height=oh, output_width=ow)
    for result in (shared, vector):
        np.testing.assert_array_equal(result.valid, reference.valid)
        np.testing.assert_array_equal(result.source_rectangles, reference.source_rectangles)
        assert not result.images[~result.valid].any()
    np.testing.assert_array_equal(shared.images, reference.images)
    diff = np.abs(vector.images.astype(np.int16) - reference.images.astype(np.int16))
    assert diff.max(initial=0) <= 1
    if (oh, ow) == (3, 4):
        np.testing.assert_array_equal(vector.images, reference.images)


@pytest.mark.parametrize('device', ['cpu', 'cuda', 'mps'])
@pytest.mark.parametrize('x,y,oh,ow', CASES)
def test_torch_candidate_against_reference(device, x, y, oh, ow):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    image = np.random.default_rng(382).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    reference = extract_cells(image, x, y, output_height=oh, output_width=ow)
    result = extract_cells_torch(torch.from_numpy(image).to(device), x, y,
                                 output_height=oh, output_width=ow)
    assert result.images.device.type == device
    np.testing.assert_array_equal(result.valid.cpu().numpy(), reference.valid)
    np.testing.assert_allclose(result.source_rectangles.cpu().numpy(), reference.source_rectangles,
                               rtol=0, atol=1e-6 if device == 'mps' else 0)
    actual = result.images.cpu().numpy()
    assert not actual[~reference.valid].any()
    diff = np.abs(actual.astype(np.int16) - reference.images.astype(np.int16))
    assert diff.max(initial=0) <= 1
    if (oh, ow) == (3, 4):
        np.testing.assert_array_equal(actual, reference.images)


@pytest.mark.parametrize('candidate', [extract_cells_shared_weights, extract_cells_vectorized])
def test_numpy_candidates_reject_bad_inputs(candidate):
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError): candidate(image.astype(np.float32), [0, 1], [0, 1])
    with pytest.raises(ValueError): candidate(image, [0, 0], [0, 1])
    with pytest.raises(ValueError): candidate(image, [0, 1], [0, 1], output_height=True)


def test_torch_candidate_rejects_bad_inputs():
    image = torch.zeros((2, 2, 3), dtype=torch.uint8)
    with pytest.raises(ValueError): extract_cells_torch(image.float(), [0, 1], [0, 1])
    with pytest.raises(ValueError): extract_cells_torch(image, [0, 0], [0, 1])
    with pytest.raises(ValueError): extract_cells_torch(image, [0, 1], [0, 1], output_width=0)
