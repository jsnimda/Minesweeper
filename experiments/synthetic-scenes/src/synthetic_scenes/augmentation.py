"""Capture-like augmentation with synchronized annotations."""
from io import BytesIO
import math

import skia
from PIL import Image, ImageEnhance, ImageFilter

from .coordinates import transform_board
from .image_conversion import image_to_pillow, pillow_to_image
from .image_geometry import capture_size, capture_scale


RESAMPLING_METHODS = ("nearest", "bilinear", "bicubic", "lanczos", "mipmap")


def _finite_nonnegative(value):
    try:
        return type(value) in (int, float) and math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _validate_adjustments(blur, brightness, contrast, jpeg_quality):
    if not all(_finite_nonnegative(value) for value in (blur, brightness, contrast)):
        raise ValueError('Invalid image adjustment')
    if jpeg_quality is not None and (type(jpeg_quality) is not int or not 1 <= jpeg_quality <= 100):
        raise ValueError('Invalid JPEG quality')


def adjust_image(image, *, blur=0., brightness=1., contrast=1., jpeg_quality=None):
    """Apply capture effects to an image in blur, brightness, contrast, JPEG order."""
    _validate_adjustments(blur, brightness, contrast, jpeg_quality)
    result = image
    if blur:
        result = result.filter(ImageFilter.GaussianBlur(blur))
    if brightness != 1.:
        result = ImageEnhance.Brightness(result).enhance(brightness)
    if contrast != 1.:
        result = ImageEnhance.Contrast(result).enhance(contrast)
    if jpeg_quality is not None:
        with BytesIO() as buffer:
            (result if result.mode == 'RGB' else result.convert('RGB')).save(buffer, format='JPEG', quality=jpeg_quality)
            buffer.seek(0)
            decoded = Image.open(buffer)
            decoded.load()
            result = decoded if decoded.mode == 'RGB' else decoded.convert('RGB')
    return result


def resize_image(image, size, method, *, box=None):
    """Resize RGB capture pixels, optionally from a fractional observation box."""
    if type(method) is not str or method not in RESAMPLING_METHODS:
        raise ValueError('Unsupported resize resampling method')
    if size == image.size and box is None:
        return image
    if method != 'mipmap':
        return image.resize(size, Image.Resampling[method.upper()], box=box)

    raster = pillow_to_image(image.convert('RGB')).withDefaultMipmaps()
    if raster is None or not raster.hasMipmaps():
        raise RuntimeError('Capture mipmap construction failed')
    sampling = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
    surface = skia.Surface(*size)
    canvas = surface.getCanvas()
    destination = skia.Rect.MakeWH(*size)
    if box is None:
        canvas.drawImageRect(raster, destination, sampling)
    else:
        canvas.drawImageRect(raster, skia.Rect.MakeLTRB(*box), destination, sampling,
                             constraint=skia.Canvas.kFast_SrcRectConstraint)
    return image_to_pillow(surface.makeImageSnapshot())


def augment_scene(image, metadata, *, resize_factor=1., blur=0., brightness=1., contrast=1., jpeg_quality=None,
                  resampling='lanczos'):
    """Resize the composed image, then apply blur, brightness, contrast and JPEG.

    Metadata stays in final image coordinates, without rounding box edges.
    No crops, clipping, rotation, or occlusion are introduced here. Unchanged
    nested metadata may be shared with the input; a no-op may also reuse the image.
    """
    if not _finite_nonnegative(resize_factor) or resize_factor == 0:
        raise ValueError('Invalid scale or blur')
    _validate_adjustments(blur, brightness, contrast, jpeg_quality)
    w, h = image.size
    size = capture_size((w, h), resize_factor)
    result = resize_image(image, size, resampling)
    result = adjust_image(result, blur=blur, brightness=brightness,
                          contrast=contrast, jpeg_quality=jpeg_quality)
    sx, sy = capture_scale((w, h), size)
    meta = dict(metadata)
    meta['boards'] = [transform_board(b, sx=sx, sy=sy) for b in metadata['boards']]
    # A render may already include a predicted capture scale. Start from native
    # dimensions on the first capture, then compose subsequent image resizes.
    total_x, total_y = sx, sy
    for previous in metadata.get('augmentations', ()):
        old_x, old_y = previous['actual_scale']
        total_x *= old_x
        total_y *= old_y
    for board in meta['boards']:
        params = board.get('style_parameters', {})
        records = params.get('symbol_legibility')
        if not records:
            continue
        updated = dict(records)
        for kind, record in records.items():
            if 'minimum_stage_dimensions' in record:
                width, height = record['native_dimensions']
                scale_x, scale_y = (total_x, total_y) if kind == 'font' else (min(total_x, total_y),) * 2
                updated[kind] = dict(record, final_dimensions=[width * scale_x, height * scale_y])
        board['style_parameters'] = dict(params, symbol_legibility=updated)
    meta['size'] = size
    meta['augmentations'] = list(metadata.get('augmentations', ()))
    meta['augmentations'].append({'resize_factor': resize_factor, 'actual_scale': (sx,sy),
        'brightness': brightness, 'contrast': contrast,
        'blur': blur, 'jpeg_quality': jpeg_quality, 'resampling': resampling})
    return result, meta
