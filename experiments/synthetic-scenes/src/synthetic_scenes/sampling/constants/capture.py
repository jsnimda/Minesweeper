"""Capture sampling defaults."""

# Capture augmentation.

RESIZE_PROBABILITY = 0.50

RESIZE_RANGE = (0.65, 1.25)

RESAMPLING_WEIGHTS = {
    "LANCZOS": 60,
    "BICUBIC": 25,
    "BILINEAR": 10,
    "NEAREST": 5,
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
