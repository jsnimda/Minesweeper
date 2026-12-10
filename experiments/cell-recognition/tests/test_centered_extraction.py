"""Centered integer crops preserve source bytes and fractional geometry."""
import numpy as np
import pytest
import torch

from cell_recognition.extraction import extract_cells
from cell_recognition.torch_extraction import extract_cells_torch


@pytest.mark.parametrize('device', ['cpu', 'cuda', 'mps'])
@pytest.mark.parametrize('pitch,size,origin,rows,cols', [
    (8., 8, 0., 3, 4),
    (10.4, 10, .2, 4, 9),
    (13.6, 14, 0., 2, 13),
    (15.5, 16, .5, 2, 5),
    (31.6, 32, 0., 3, 4),
    (32., 32, 0., 2, 3),
    (10.4, 10, -10.4, 4, 7),
])
def test_direct_crops_exact(device, pitch, size, origin, rows, cols, monkeypatch):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    x = origin + np.arange(cols+1) * pitch
    y = origin + np.arange(rows+1) * pitch
    image = np.random.default_rng(13).integers(0, 256, (int(np.ceil(y[-1])), int(np.ceil(x[-1])), 3), dtype=np.uint8)
    expected = np.zeros((rows, cols, size, size, 3), dtype=np.uint8)
    valid = np.zeros((rows, cols), dtype=bool)
    for r in range(rows):
        for c in range(cols):
            if x[c] < 0 or y[r] < 0 or x[c+1] > image.shape[1] or y[r+1] > image.shape[0]:
                continue
            valid[r,c] = True
            left = round(x[c] + (x[c+1]-x[c]-size)/2)
            top = round(y[r] + (y[r+1]-y[r]-size)/2)
            expected[r,c] = image[top:top+size,left:left+size]
    def unexpected(*args, **kwargs):
        pytest.fail('Eligible direct crop must not interpolate')
    monkeypatch.setattr('cell_recognition.extraction._axis_weights', unexpected)
    monkeypatch.setattr('cell_recognition.torch_extraction._axis_weights', unexpected)
    kw = dict(output_height=size, output_width=size, extraction_method='hybrid')
    a = extract_cells(image, x, y, **kw)
    b = extract_cells_torch(torch.from_numpy(image).to(device), x, y, **kw)
    np.testing.assert_array_equal(a.images, expected)
    np.testing.assert_array_equal(b.images.cpu().numpy(), expected)
    np.testing.assert_array_equal(a.valid, valid)
    np.testing.assert_array_equal(b.valid.cpu().numpy(), valid)
    np.testing.assert_array_equal(a.source_rectangles, b.source_rectangles)
    np.testing.assert_array_equal(a.source_rectangles[0,:,0], x[:-1])
    np.testing.assert_array_equal(a.source_rectangles[:,0,3], y[1:])
    assert b.images.device.type == device


@pytest.mark.parametrize('x,y,size', [
    ([0,7.6,15.2], [0,7.6,15.2], 8),
    ([0,32.4,64.8], [0,32.4,64.8], 32),
    ([0,40.2,80.4], [0,40.2,80.4], 32),
    ([0,10.4,20.8], [0,11.6,23.2], 11),
    ([0,10.4,21.6], [0,10.4,20.8], 10),
    ([0,10.4,20.8], [0,10.4,20.8], 32),
    ([-25,-15], [-25,-15], 10),
])
def test_hybrid_falls_back_to_existing_fractional_method(x,y,size):
    image = np.random.default_rng(23).integers(0,256,(100,100,3),dtype=np.uint8)
    kw = dict(output_height=size, output_width=size)
    for fn, rgb in [(extract_cells, image), (extract_cells_torch, torch.from_numpy(image))]:
        a = fn(rgb,x,y,**kw)
        b = fn(rgb,x,y,**kw,extraction_method='hybrid')
        np.testing.assert_array_equal(a.images,b.images)
        np.testing.assert_array_equal(a.valid,b.valid)
        np.testing.assert_array_equal(a.source_rectangles,b.source_rectangles)


def test_centering_changes_offset_from_top_left():
    image = np.tile(np.arange(200,dtype=np.uint8)[None,:,None],(20,1,3))
    x = 13.6*np.arange(14)
    cells = extract_cells(image,x,[0,13.6],output_height=14,output_width=14,extraction_method='hybrid')
    assert round(x[11]) == 150
    assert cells.images[0,11,0,0,0] == 149


@pytest.mark.parametrize('fn', [extract_cells, extract_cells_torch])
def test_invalid_method(fn):
    image = np.zeros((10,10,3),dtype=np.uint8)
    if fn is extract_cells_torch:
        image = torch.from_numpy(image)
    with pytest.raises(ValueError,match='extraction_method'):
        fn(image,[0,10],[0,10],extraction_method='invalid')
