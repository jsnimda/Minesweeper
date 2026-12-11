"""Deterministic RGB preprocessing shared by training and inference."""
import numpy as np
from PIL import Image
import torch


def input_size(size):
    w, h = size
    if any(type(v) is not int or v < 1 for v in (w, h)):
        raise ValueError('Invalid image size')
    height = max(8, min(48, h))
    return max(1, round(w * height / h)), height


def preprocess_image(image):
    if image.mode != 'RGB':
        raise ValueError('Expected RGB image')
    size = input_size(image.size)
    if size == image.size:
        return image
    return image.resize(size, Image.Resampling.NEAREST if image.height < size[1] else Image.Resampling.BOX)


def image_tensor(image):
    """Convert RGB pixels to a CHW float tensor in the training range."""
    if image.mode != 'RGB':
        raise ValueError('Expected RGB image')
    return torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(2, 0, 1).float().div_(255)
