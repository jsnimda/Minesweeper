"""Validated, renderer-independent reader for captured numeric display crops."""
import json
from pathlib import Path

from PIL import Image

from .crops import (box_values, contains, input_size, minimum_ctc_width, preprocess_image,
                    validate_display)
from .generation_config import COMPONENTS, SPLITS, STYLES
from .values import expected_text
from synthetic_scenes.source_rejection import SourceRejected


def validate_record(record, split, index):
    identity = f'{index:06d}'
    if (record['id'] != identity or record['image'] != f'images/{identity}.png'
            or record['split'] != split or record['style'] not in STYLES
            or record['component'] not in COMPONENTS):
        raise ValueError('Invalid record identity or classification')
    size = record['size']
    width, _ = input_size(size)
    if not 6 <= size[1] <= 72:
        raise ValueError('Invalid captured crop height')
    if record['text'] != expected_text(record['style'], record['component'], record['value']):
        raise ValueError('Invalid displayed transcription')
    try:
        validate_display(record, (0, 0, *size))
    except SourceRejected as exc:
        raise ValueError(str(exc)) from exc
    if width < minimum_ctc_width(record['text']):
        raise ValueError('Insufficient CTC input width')
    source = record['source']
    if 'render_mode' in source:
        mode = source['render_mode']
        window = box_values(source['render_window'])
        region = tuple(source['region_size'])
        native = tuple(source['native_size'])
        if (mode not in ('numeric', 'full_region') or len(region) != 2
                or any(type(v) is not int or v < 1 for v in (*region, *native))
                or any(type(v) is not int for v in window)
                or not contains((0, 0, *region), window)
                or (window[2] - window[0], window[3] - window[1]) != native
                or (mode == 'full_region' and window != (0, 0, *region))):
            raise ValueError('Invalid source render window')
    crop = box_values(source['crop'])
    if any(type(v) is not int for v in crop) or not contains((0, 0, *source['captured_size']), crop):
        raise ValueError('Invalid source crop')
    if (crop[2]-crop[0], crop[3]-crop[1]) != tuple(size):
        raise ValueError('Source crop size mismatch')
    if (type(record['attempts']) is not int or record['attempts'] < 1
            or any(type(n) is not int or n < 1 for n in record['rejections'].values())
            or sum(record['rejections'].values()) != record['attempts'] - 1):
        raise ValueError('Invalid attempt accounting')


class NumericDataset:
    """Index records in manifest order; load and validate RGB PNGs on access."""
    def __init__(self, root, split):
        if split not in SPLITS:
            raise ValueError('Unknown dataset split')
        self.root = Path(root)
        if (self.root / '_INCOMPLETE').exists():
            raise ValueError('Dataset export is incomplete')
        descriptor = json.loads((self.root / 'dataset.json').read_text(encoding='utf-8'))
        if type(descriptor['schema_version']) is not int or descriptor['schema_version'] != 1:
            raise ValueError('Unsupported numeric dataset schema')
        counts = descriptor['counts']
        if set(counts) != set(SPLITS) or any(type(n) is not int or n < 0 for n in counts.values()):
            raise ValueError('Invalid split counts')
        self.descriptor = descriptor
        self.directory = self.root / split
        self.records = []
        with (self.directory / 'annotations.jsonl').open(encoding='utf-8') as stream:
            for index, line in enumerate(stream):
                record = json.loads(line)
                validate_record(record, split, index)
                if not (self.directory / record['image']).is_file():
                    raise ValueError(f'Missing image: {record["image"]}')
                self.records.append(record)
        if len(self.records) != counts[split]:
            raise ValueError('Manifest count differs from descriptor')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.directory / record['image']) as image:
            if image.format != 'PNG' or image.mode != 'RGB' or image.size != tuple(record['size']):
                raise ValueError(f'Image does not match record: {record["id"]}')
            image.load()
            return preprocess_image(image.copy()), record
