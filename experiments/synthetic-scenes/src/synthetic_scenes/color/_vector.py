"""Array operations for batches of colors, using the scalar conversion coefficients."""

import numpy as np

from .math import _linear_to_oklab_components, _oklab_to_linear_components, srgb_to_linear


# A bytes-backed array cannot be made writeable, including through setflags.
_LINEAR_RGB_LUT = np.frombuffer(
    np.array([srgb_to_linear((value / 255.0,) * 3)[0] for value in range(256)], dtype=np.float64).tobytes(),
    dtype=np.float64,
)


def oklch_to_linear(lch):
    lightness, chroma, hue = lch.T
    angle = np.radians(hue)
    return np.stack(
        _oklab_to_linear_components(lightness, chroma * np.cos(angle), chroma * np.sin(angle)),
        axis=-1,
    )


def linear_gamut_mask(linear):
    return np.all(np.isfinite(linear) & (linear >= 0.0) & (linear <= 1.0), axis=-1)


def linear_to_quantized(linear):
    # Call only on in-gamut values; do not clip out-of-gamut colors.
    encoded = np.empty_like(linear)
    low = linear <= 0.0031308
    encoded[low] = 12.92 * linear[low]
    encoded[~low] = 1.055 * linear[~low] ** (1 / 2.4) - 0.055
    return np.floor(encoded * 255 + 0.5).astype(np.uint8)


def quantized_properties(rgb):
    linear = _LINEAR_RGB_LUT[rgb]
    lab = np.stack(_linear_to_oklab_components(*linear.T, np.cbrt), axis=-1)
    luminance = 0.2126 * linear[:, 0] + 0.7152 * linear[:, 1] + 0.0722 * linear[:, 2]
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    hue = np.where(chroma > 1e-7, np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360, 0.0)
    lch = np.column_stack((lab[:, 0], chroma, hue))
    return lab, lch, luminance


def scope_mask(scope, lch):
    lightness, chroma, hue = lch.T
    lo, hi = scope.hue
    if (lo, hi) == (0, 360):
        hue_ok = np.ones(len(lch), dtype=bool)
    else:
        lo, hi = lo % 360, hi % 360
        hue_ok = (hue >= lo) & (hue <= hi) if lo <= hi else (hue >= lo) | (hue <= hi)
        hue_ok |= chroma <= 1e-7
    return (
        (lightness >= scope.lightness[0] - 1e-7)
        & (lightness <= scope.lightness[1] + 1e-7)
        & (chroma >= scope.chroma[0] - 1e-7)
        & (chroma <= scope.chroma[1] + 1e-7)
        & hue_ok
    )
