"""Lossless, independently owned RGB image payloads."""
from dataclasses import dataclass
from enum import Enum
from io import BytesIO

import numpy as np
from PIL import Image, features


class ImageFormat(str, Enum):
    RAW_RGB = 'raw_rgb'
    PNG = 'png'
    WEBP = 'webp'


@dataclass(frozen=True, slots=True)
class StoredImage:
    format: ImageFormat
    width: int
    height: int
    data: bytes


class ImageStorage:
    """Encode/decode uint8 RGB arrays; each payload identifies its own format."""
    def __init__(self, backend: ImageFormat = ImageFormat.RAW_RGB):
        self.select_backend(backend)

    @staticmethod
    def supported_formats() -> tuple[ImageFormat, ...]:
        formats = [ImageFormat.RAW_RGB, ImageFormat.PNG]
        if features.check('webp'):
            formats.append(ImageFormat.WEBP)
        return tuple(formats)

    def select_backend(self, backend: ImageFormat) -> None:
        try:
            backend = ImageFormat(backend)
        except (ValueError, TypeError) as exc:
            raise ValueError('Unsupported image format') from exc
        if backend not in self.supported_formats():
            raise ValueError(f'Image format unavailable: {backend.value}')
        self.backend = backend

    def encode(self, image: np.ndarray) -> StoredImage:
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
                or image.shape[2] != 3 or not image.shape[0] or not image.shape[1]):
            raise ValueError('Expected a nonempty uint8 RGB array')
        height, width, _ = image.shape
        try:
            if self.backend == ImageFormat.RAW_RGB:
                data = image.tobytes(order='C')
            else:
                output = BytesIO()
                pil_image = Image.fromarray(np.ascontiguousarray(image), 'RGB')
                if self.backend == ImageFormat.WEBP:
                    pil_image.save(output, format='WEBP', lossless=True, exact=True)
                else:
                    pil_image.save(output, format='PNG')
                data = output.getvalue()
        except Exception as exc:
            raise ValueError('Image encoding failed') from exc
        return StoredImage(self.backend, width, height, data)

    def decode(self, payload: StoredImage) -> np.ndarray:
        try:
            if payload.format == ImageFormat.RAW_RGB:
                result = np.frombuffer(payload.data, dtype=np.uint8).reshape(payload.height, payload.width, 3).copy()
            elif payload.format in (ImageFormat.PNG, ImageFormat.WEBP):
                with Image.open(BytesIO(payload.data)) as image:
                    if image.format != payload.format.value.upper() or image.mode != 'RGB' or image.size != (payload.width, payload.height):
                        raise ValueError('Image metadata does not match payload')
                    result = np.array(image, dtype=np.uint8, copy=True, order='C')
            else:
                raise ValueError('Unsupported image format')
            return result
        except Exception as exc:
            raise ValueError('Image decoding failed') from exc
