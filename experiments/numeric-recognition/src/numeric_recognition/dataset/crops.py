"""Capture-local crop validation and deterministic model preprocessing."""
import math

from PIL import Image

from synthetic_scenes.coordinates import intersects, transform_numeric_displays
from synthetic_scenes.source_rejection import SourceRejected
from synthetic_scenes.minesweeper.numeric_legibility import minimum_dimensions
from ..labels import encode_text


def box_values(box):
    if (not isinstance(box, (tuple, list)) or len(box) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
            or box[0] >= box[2] or box[1] >= box[3]):
        raise ValueError('Invalid xyxy box')
    return tuple(box)


def contains(outer, inner):
    return all((outer[0] <= inner[0], outer[1] <= inner[1],
                outer[2] >= inner[2], outer[3] >= inner[3]))


def input_size(size):
    w, h = size
    if any(type(v) is not int or v < 1 for v in (w, h)):
        raise ValueError('Invalid image size')
    height = max(8, min(48, h))
    return max(1, round(w * height / h)), height


def preprocess_image(image):
    """Keep native captured size within the model's supported height range."""
    if image.mode != 'RGB':
        raise ValueError('Expected RGB image')
    size = input_size(image.size)
    if size == image.size:
        return image
    return image.resize(size, Image.Resampling.NEAREST if image.height < size[1] else Image.Resampling.BOX)


def minimum_ctc_width(text):
    labels = encode_text(text)
    return len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))


def validate_display(display, crop, *, min_ink_height=0., min_ink_width=0., min_ink_gap=0., legacy_thresholds=False):
    text = display['text']
    if not text or minimum_ctc_width(text) < 1 or type(display['value']) is not int:
        raise ValueError('Invalid display transcription or value')
    box_values(display['box'])
    if len(display['characters']) != len(text):
        raise ValueError('Character count differs from transcription')
    previous_right = None
    for i, (ch, character) in enumerate(zip(text, display['characters'], strict=True)):
        if character['character'] != ch or type(character['index']) is not int or character['index'] != i:
            raise ValueError('Character annotation differs from transcription')
        box_values(character['slot_box'])
        if character['ink_box'] is None:
            raise SourceRejected('Empty character ink bounds', reason='empty_ink')
        ink = box_values(character['ink_box'])
        if min_ink_gap and previous_right is not None and ink[0] - previous_right + 1e-7 < min_ink_gap:
            raise SourceRejected('Insufficient nominal adjacent ink gap', reason='small_gap')
        previous_right = ink[2]
        if not contains(crop, ink):
            raise SourceRejected('Character ink extends outside crop', reason='clipped_ink')
        if legacy_thresholds:
            wmin = min_ink_width
            hmin = min_ink_height if ch.isdigit() else min(min_ink_height, 1.)
        else:
            wmin, hmin = minimum_dimensions(ch, min_ink_height, min_ink_width)
        if ink[3] - ink[1] + 1e-7 < hmin or ink[2] - ink[0] + 1e-7 < wmin:
            raise SourceRejected('Insufficient nominal character resolution', reason='small_ink')


def extract_crop(image, metadata, component, rng, mode, *, min_ink_height, min_ink_width, min_ink_gap=0.):
    displays = metadata['numeric_displays']
    display = displays[component]
    x0, y0, x1, y1 = box_values(display['box'])
    w, h = x1-x0, y1-y0
    if mode == 'expanded':
        x0 -= rng.uniform(0, .2) * w; x1 += rng.uniform(0, .2) * w
        y0 -= rng.uniform(0, .2) * h; y1 += rng.uniform(0, .2) * h
    elif mode == 'perturbed':
        x0 += rng.uniform(-.1, .1) * w; x1 += rng.uniform(-.1, .1) * w
        y0 += rng.uniform(-.1, .1) * h; y1 += rng.uniform(-.1, .1) * h
    elif mode != 'exact':
        raise ValueError('Invalid crop mode')
    crop = (max(0, math.floor(x0)), max(0, math.floor(y0)),
            min(image.width, math.ceil(x1)), min(image.height, math.ceil(y1)))
    box_values(crop)
    validate_display(display, crop, min_ink_height=min_ink_height, min_ink_width=min_ink_width, min_ink_gap=min_ink_gap)
    # Reject foreign text from the other control. Conservatively exclude any grid overlap.
    other = next(name for name in displays if name != component)
    if (any(c['ink_box'] is not None and intersects(crop, c['ink_box']) for c in displays[other]['characters'])
            or intersects(crop, metadata['boxes']['grid'])):
        raise SourceRejected('Crop overlaps neighboring numeric content', reason='foreign_content')
    cropped = image.crop(crop)
    if cropped.height < 6:
        raise SourceRejected('Captured crop too short', reason='crop_height_small')
    if cropped.height > 72:
        raise SourceRejected('Captured crop too tall', reason='crop_height_large')
    if input_size(cropped.size)[0] < minimum_ctc_width(display['text']):
        raise SourceRejected('Insufficient CTC input width', reason='ctc_width')
    local = transform_numeric_displays({component: display}, dx=-crop[0], dy=-crop[1])[component]
    return cropped, local, crop
