"""Explicit lossless PNG encoding for RGB images."""
from io import BytesIO
from pathlib import Path


def validate_png_options(encoder, compression=None):
    if encoder not in ('pillow', 'fpng'):
        raise ValueError(f'Unsupported PNG encoder: {encoder!r}')
    if encoder == 'pillow':
        if type(compression) is not int or not 0 <= compression <= 9:
            raise ValueError('PNG compression must be an integer from 0 to 9')
    elif compression is not None:
        raise ValueError('PNG compression applies only to Pillow')


def encode_png(image, *, encoder='pillow', compression=None):
    """Return encoded PNG bytes; Pillow requires an explicit compression level."""
    validate_png_options(encoder, compression)
    if image.mode != 'RGB':
        raise ValueError('PNG encoding requires an RGB image')
    if encoder == 'pillow':
        with BytesIO() as buffer:
            image.save(buffer, format='PNG', compress_level=compression)
            return buffer.getvalue()
    try:
        import fpng
    except ImportError as exc:
        raise ImportError('The fpng PNG encoder requires the fpng package') from exc
    import numpy as np
    return bytes(fpng.from_ndarray(np.asarray(image)))


def export_png(image, path, *, encoder='pillow', compression=None):
    """Write a PNG, using Pillow's direct file path when selected."""
    validate_png_options(encoder, compression)
    if image.mode != 'RGB':
        raise ValueError('PNG encoding requires an RGB image')
    if encoder == 'pillow':
        image.save(path, format='PNG', compress_level=compression)
    else:
        Path(path).write_bytes(encode_png(image, encoder=encoder, compression=compression))
