"""Capture sampling defaults."""

# Capture augmentation.

RESIZE_RANGE = (0.65, 1.25)

RESAMPLING_WEIGHTS = {
    "LANCZOS": 100,
}

BLUR_WEIGHTS = {
    0.00: 100,
}

JPEG_QUALITY_WEIGHTS = {
    None: 50,
    85: 25,
    95: 25,
}

BRIGHTNESS_RANGE = (1.00, 1.00)
CONTRAST_RANGE = (1.00, 1.00)
