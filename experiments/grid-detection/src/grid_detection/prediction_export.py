"""Validate and load Ultralytics 8.4 detection JSON exports."""
import json
import math
from pathlib import Path

from PIL import Image
from grid_detection.dataset.yolo import YOLO_CLASSES

# Validation's default detection threshold. Scores in JSON are rounded to 5 decimals.
EXPORT_CONFIDENCE = 0.001
MIN_DIAGNOSTIC_CONFIDENCE = 0.00101


def convert_export(entries, image_paths, root):
    """Convert one-based categories and original-pixel xywh to normalized xyxy.

    Every processed image is represented, even if it has no detections. File names
    must be unique because the upstream JSON export records only the basename.
    """
    root = Path(root).resolve()
    images = {}
    by_name = {}
    for image_path in image_paths:
        path = Path(image_path).resolve()
        relative = path.relative_to(root).as_posix()
        if path.name in by_name or relative in images:
            raise ValueError('Prediction export requires unique image filenames')
        with Image.open(path) as image:
            width, height = image.size
        if width <= 0 or height <= 0: raise ValueError('Invalid image dimensions')
        by_name[path.name] = relative
        images[relative] = {'size': [width, height], 'predictions': []}
    for entry in entries:
        name = entry.get('file_name')
        if name not in by_name: raise ValueError('Prediction references an unknown image')
        expected_id = int(Path(name).stem) if Path(name).stem.isnumeric() else Path(name).stem
        if entry.get('image_id') != expected_id: raise ValueError('Prediction image identity mismatch')
        category, score, box = entry.get('category_id'), entry.get('score'), entry.get('bbox')
        if type(category) is not int or not 1 <= category <= len(YOLO_CLASSES):
            raise ValueError('Prediction category is incompatible')
        if not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box):
            raise ValueError('Invalid prediction box')
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid prediction confidence')
        x, y, w, h = box
        if w < 0 or h < 0: raise ValueError('Invalid prediction box size')
        image = images[by_name[name]]; width, height = image['size']
        image['predictions'].append([category - 1, [x/width, y/height, (x+w)/width, (y+h)/height], score])
    return {'schema': 1, 'format': 'ultralytics-8.4-json-xywh', 'classes': list(YOLO_CLASSES),
            'export_confidence': EXPORT_CONFIDENCE, 'minimum_diagnostic_confidence': MIN_DIAGNOSTIC_CONFIDENCE,
            'score_decimals': 5, 'images': images}


def load_export(path, records, split, confidence):
    if not MIN_DIAGNOSTIC_CONFIDENCE <= confidence <= 1:
        raise ValueError(f'Diagnostic confidence must be between {MIN_DIAGNOSTIC_CONFIDENCE} and 1 for this export')
    data = json.loads(Path(path).read_text())
    if (not isinstance(data, dict) or data.get('schema') != 1 or data.get('format') != 'ultralytics-8.4-json-xywh'
            or data.get('classes') != list(YOLO_CLASSES) or data.get('export_confidence') != EXPORT_CONFIDENCE
            or data.get('minimum_diagnostic_confidence') != MIN_DIAGNOSTIC_CONFIDENCE or data.get('score_decimals') != 5):
        raise ValueError('Incompatible prediction export')
    expected = [r['image'] for r in records if r.get('split') == split]
    images = data.get('images')
    if len(expected) != len(set(expected)) or not isinstance(images, dict) or set(images) != set(expected):
        raise ValueError('Prediction export does not cover the selected split')
    result = {}
    for name, image in images.items():
        if (not isinstance(image, dict) or not isinstance(image.get('predictions'), list)
                or not isinstance(image.get('size'), list) or len(image['size']) != 2
                or any(type(v) is not int or v <= 0 for v in image['size'])):
            raise ValueError('Invalid prediction export')
        predictions = []
        for value in image['predictions']:
            if not isinstance(value, list) or len(value) != 3: raise ValueError('Invalid prediction export')
            cls, box, score = value
            if (type(cls) is not int or not 0 <= cls < len(YOLO_CLASSES) or not isinstance(box, list) or len(box) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
                    or box[0] > box[2] or box[1] > box[3] or type(score) not in (int, float)
                    or not math.isfinite(score) or not 0 <= score <= 1):
                raise ValueError('Invalid prediction export')
            if score >= confidence: predictions.append((cls, tuple(box), score))
        result[name] = predictions
    return result
