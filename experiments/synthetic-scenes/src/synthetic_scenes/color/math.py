"""Color conversions. RGB inputs and outputs use the normalized sRGB scale."""

import math


def srgb_to_linear(rgb):
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)


def linear_to_srgb(rgb):
    return tuple(12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055 for c in rgb)


def _linear_to_oklab_components(r, g, b, cube_root):
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = (cube_root(x) for x in (l, m, s))
    return (
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    )


def linear_to_oklab(rgb):
    return _linear_to_oklab_components(
        *rgb, lambda x: math.copysign(abs(x) ** (1 / 3), x),
    )


def _oklab_to_linear_components(lightness, a, b):
    l = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return (
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    )


def oklab_to_linear(lab):
    return _oklab_to_linear_components(*lab)


def oklab_to_oklch(lab):
    lightness, a, b = lab
    chroma = math.hypot(a, b)
    return lightness, chroma, (math.degrees(math.atan2(b, a)) % 360 if chroma > 1e-7 else 0.0)


def oklch_to_oklab(lch):
    lightness, chroma, hue = lch
    angle = math.radians(hue)
    return lightness, chroma * math.cos(angle), chroma * math.sin(angle)


def srgb_to_oklab(rgb):
    return linear_to_oklab(srgb_to_linear(rgb))


def oklab_to_srgb(lab):
    return linear_to_srgb(oklab_to_linear(lab))


def in_srgb_gamut(rgb):
    return all(math.isfinite(c) and 0 <= c <= 1 for c in rgb)


def quantize_rgb(rgb):
    if not in_srgb_gamut(rgb):
        raise ValueError("RGB is outside the sRGB gamut")
    return tuple(int(math.floor(c * 255 + 0.5)) for c in rgb)


def relative_luminance(rgb):
    r, g, b = srgb_to_linear(rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(rgb1, rgb2):
    a, b = sorted((relative_luminance(rgb1), relative_luminance(rgb2)))
    return (b + 0.05) / (a + 0.05)


def color_distance(lab1, lab2):
    return math.dist(lab1, lab2)
