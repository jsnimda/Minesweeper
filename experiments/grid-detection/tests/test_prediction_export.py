import json
import pytest
from PIL import Image
from grid_detection.prediction_export import convert_export, load_export


def test_json_conversion_identity_empty_and_threshold(tmp_path):
    first = tmp_path / '000001.png'; second = tmp_path / '000002.png'
    Image.new('RGB', (100, 50)).save(first)
    Image.new('RGB', (100, 50)).save(second)
    entries = [{'file_name': first.name, 'image_id': 1, 'category_id': 2,
                'bbox': [10., 5., 20., 10.], 'score': .24999},
               {'file_name': first.name, 'image_id': 1, 'category_id': 1,
                'bbox': [0., 0., 100., 50.], 'score': .25}]
    data = convert_export(entries, [first, second], tmp_path)
    assert data['images'][first.name]['predictions'][0] == [1, [.1, .1, .3, .3], .24999]
    assert data['images'][second.name]['predictions'] == []
    path = tmp_path / 'export.json'; path.write_text(json.dumps(data))
    records = [{'image': p.name, 'split': 'test'} for p in (first, second)]
    predictions = load_export(path, records, 'test', .25)
    assert predictions[first.name] == [(0, (0., 0., 1., 1.), .25)]
    assert predictions[second.name] == []
    with pytest.raises(ValueError, match='confidence'):
        load_export(path, records, 'test', .001)
    with pytest.raises(ValueError, match='cover'):
        load_export(path, records[:1], 'test', .25)


@pytest.mark.parametrize('change', [{'image_id': 2}, {'file_name': 'other.png'}, {'category_id': 0}])
def test_invalid_upstream_identity_is_rejected(tmp_path, change):
    path = tmp_path / '1.png'; Image.new('RGB', (10, 10)).save(path)
    entry = {'file_name': '1.png', 'image_id': 1, 'category_id': 1, 'bbox': [0, 0, 1, 1], 'score': .5} | change
    with pytest.raises(ValueError): convert_export([entry], [path], tmp_path)
