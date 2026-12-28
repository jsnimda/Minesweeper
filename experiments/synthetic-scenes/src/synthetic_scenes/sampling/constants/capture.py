"""Capture sampling defaults."""

# Capture augmentation.

RESIZE_PROBABILITY = 0.50

RESIZE_RANGE = (0.65, 1.25)

UPSAMPLING_WEIGHTS = {
    "nearest": 25,
    "bilinear": 25,
    "bicubic": 25,
    "lanczos": 25,
    "mipmap": 0,
}

DOWNSAMPLING_WEIGHTS = {
    "nearest": 0,
    "bilinear": 25,
    "bicubic": 25,
    "lanczos": 25,
    "mipmap": 25,
}

BLUR_WEIGHTS = {
    0.00: 100,
}

JPEG_QUALITY_WEIGHTS = {
    None: 70,
    85: 10,
    95: 20,
}

BRIGHTNESS_RANGE = (1.00, 1.00)
CONTRAST_RANGE = (1.00, 1.00)
