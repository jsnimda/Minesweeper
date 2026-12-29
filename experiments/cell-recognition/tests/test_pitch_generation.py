"""Pitch geometry and actual Pillow capture, independent of Skia and font assets."""
from copy import deepcopy
from random import Random

import numpy as np
from PIL import Image
import pytest

from cell_recognition.dataset.generation_config import GenerationConfig
from synthetic_scenes.pitch_capture import padded_size, lattice_edges, pad_grid
from cell_recognition.dataset.schema import extraction_size
from cell_recognition.dataset.schema import validate_annotation, source_input_size
from cell_recognition.extraction import extract_cells
from synthetic_scenes.augmentation import augment_scene
from synthetic_scenes.image_geometry import capture_size


def test_extraction_limits_are_independent_of_pitch():
    assert extraction_size(7.9, 7.9) == 8
    assert extraction_size(64., 64.) == 32


@pytest.mark.parametrize('gap', [0, 1, 2, 3, 4])
@pytest.mark.parametrize('requested', [8., 13.68, 24., 45.])
def test_full_pitch_capture_preserves_pixels_and_fractional_lattice(gap, requested):
    pitch, rows, columns = 24, 5, 7
    size = (columns*pitch-gap, rows*pitch-gap)
    image = Image.new('RGB', size, (9, 19, 29))
    image.putpixel((0, 0), (220, 10, 15))
    board = {'rows': rows, 'columns': columns, 'style_parameters': {'gap': gap, 'pitch_x': pitch, 'pitch_y': pitch},
             'boxes': {'grid': (0, 0, *size)}, 'x_edges': [0., size[0]], 'y_edges': [0., size[1]]}
    annotations = {'size': size, 'boards': [board]}
    padded, metadata = pad_grid(image, annotations, background=(9, 19, 29))
    pad = (gap+1)//2
    assert padded.size == padded_size(size, gap)
    assert padded.crop((pad, pad, pad+size[0], pad+size[1])).tobytes() == image.tobytes()
    assert annotations['boards'][0]['x_edges'] == [0., size[0]]
    factor = requested / pitch
    captured, metadata = augment_scene(padded, metadata, resize_factor=factor)
    transformed = metadata['boards'][0]
    if factor == 1:
        assert captured.tobytes() == padded.tobytes()
    else:
        assert captured.tobytes() == padded.resize(captured.size, Image.Resampling.LANCZOS).tobytes()
    for key, count, actual, before in zip(('x_edges', 'y_edges'), (columns, rows), captured.size, padded.size):
        assert transformed[key] == pytest.approx(lattice_edges(count, pitch, gap, actual/before))
        assert np.diff(transformed[key]) == pytest.approx([pitch*actual/before]*count)
        assert transformed[key][0] >= 0 and transformed[key][-1] <= actual+1e-9
    # Clamp only floating-point noise at exact image boundaries, just as the generator does.
    x, y = [np.minimum(transformed[key], extent) for key, extent in zip(('x_edges', 'y_edges'), captured.size)]
    output_size = extraction_size(pitch*captured.width/padded.width, pitch*captured.height/padded.height)
    cells = extract_cells(np.array(captured), x, y, output_height=output_size, output_width=output_size)
    assert cells.valid.all() and cells.images.shape == (rows, columns, output_size, output_size, 3)


def test_schema_preserves_odd_gap_full_edges(record_v5):
    manifest, annotation = deepcopy(record_v5)
    source, p = annotation['source'], annotation['provenance']
    params = source['rendering']['style_parameters']
    factor = 187/181
    font = params['symbol_legibility']['font']
    font['final_dimensions'] = [value * factor for value in font['native_dimensions']]
    params.update(gap=1, cell_size=19, base_cell_size=19, cell_width=19, cell_height=19)
    source['rendering']['native_size'] = [179, 179]
    for key in ('x_edges', 'y_edges'):
        source[key] = lattice_edges(9, 20, 1, factor)
    for key in ('requested_scene', 'fitted_scene', 'resolved_scene'):
        p[key]['windows'][0]['content']['appearance']['cell_size'] = 19
    p['resolved_scene']['layout'][0].update(cell_size=19, content_size=[179, 179])
    p['sampling']['games'][0]['board']['cell_size'] = 19
    for key in ('fitted_scene', 'resolved_scene'):
        p[key]['windows'][0]['content']['appearance']['legibility_capture_scale'] = [factor, factor]
        p[key]['windows'][0]['content']['appearance']['legibility_pitch_scale'] = [factor, factor]
    p['capture_transform'].update(resize_factor=factor, actual_scale=[factor, factor])
    p['sampling']['capture']['resize_factor'] = factor
    p['pitch_sampling']['requested_pitch'] = 20*factor
    p['final_pitch'] = [20*factor]*2
    validate_annotation(annotation, manifest=manifest)
    assert source_input_size(source) == (21, 21)
    assert source['x_edges'][0] > 0 and source['x_edges'][-1] < 187
    source['x_edges'][0] = 0
    with pytest.raises(ValueError, match='cell boundaries'):
        validate_annotation(annotation, manifest=manifest)
