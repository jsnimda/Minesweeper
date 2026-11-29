"""Color measures and feasibility rules for strong palettes, without renderer imports."""

import math
import re


PALETTE_VERSION = "strong-srgb-v1"
# Leave a dead band between nearly equal-luminance palettes and ordered ones.
# RGB separation keeps the nearly equal case chromatic without a brightness floor.
MIN_ORDERED_LUMINANCE_GAP = .12
MAX_SIMILAR_LUMINANCE_GAP = .025
MIN_SURFACE_SEPARATION = .13
MIN_GOOGLE_PARITY_SEPARATION = .085
MIN_EXPLOSION_SEPARATION = .06
# Prefer a clearer signal for digit shapes than for secondary overlays. These
# are candidate filters on paint colors, with no claim about rendered pixels.
MIN_CONTRAST = {
    "digits": 3., "question_mark": 2.5, "mine_body": 2.5,
    "flag_components": 2.5, "flag_on_surfaces": 2.5, "wrong_flag_cross": 1.65,
}
SYMBOL_ROLES = ("question_mark", "flag_fill", "flag_ink", "mine_body", "exploded_fill", "wrong_flag_cross")


def rgb_channels(color):
    if type(color) is not str or re.fullmatch(r"#[0-9a-fA-F]{6}", color) is None:
        raise ValueError("strong palette colors must be opaque sRGB #RRGGBB")
    return tuple(channel / 255 for channel in bytes.fromhex(color[1:]))


def linear_rgb(color):
    return tuple(map(_linear, rgb_channels(color)))


def _linear(channel):
    return channel / 12.92 if channel <= .04045 else ((channel + .055) / 1.055) ** 2.4


def _luma(linear):
    return sum(c * weight for c, weight in zip(linear, (.2126, .7152, .0722)))


def encoded_luminance(rgb):
    return _luma(map(_linear, rgb))


def luminance(color):
    return encoded_luminance(rgb_channels(color))


def separation(a, b):
    """RMS distance of linear RGB components, on a 0–1 scale."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(linear_rgb(a), linear_rgb(b))) / 3)


def surface_relationship(covered, revealed):
    delta = luminance(covered) - luminance(revealed)
    if separation(covered, revealed) < MIN_SURFACE_SEPARATION:
        return None
    if delta <= -MIN_ORDERED_LUMINANCE_GAP:
        return "covered_darker"
    if delta >= MIN_ORDERED_LUMINANCE_GAP:
        return "covered_brighter"
    if abs(delta) <= MAX_SIMILAR_LUMINANCE_GAP:
        return "similar_chromatic"
    return None


def _blend_encoded(a, b, amount):
    return "#" + bytes(round(x + (y - x) * amount)
                       for x, y in zip(bytes.fromhex(a[1:]), bytes.fromhex(b[1:]))).hex()


def _span(*colors):
    values = tuple(map(luminance, colors))
    return min(values), max(values)


def contrast(first, second):
    return (max(first, second) + .05) / (min(first, second) + .05)


def ink_contrast(color, spans):
    ink = luminance(color)
    return min(contrast(ink, min(max(ink, low), high)) for low, high in spans)


def _flag_contrast(fill, ink, spans):
    first, second = luminance(fill), luminance(ink)
    midpoint = math.sqrt((first + .05) * (second + .05)) - .05
    return min(max(contrast(first, bg), contrast(second, bg))
               for low, high in spans for bg in (low, high, min(max(midpoint, low), high)))


def surface_spans(style, surfaces):
    """Luminance bounds for the symbol-bearing area, excluding tile outlines.

    The Windows 7 proxy broadens the resolved stops toward representative
    reflection and shadow. It does not reproduce Skia or bound every pixel.
    """
    if style == "classic":
        covered = [_span(surfaces["covered_face"])]
        revealed = [_span(surfaces["revealed_face"])]
    elif style == "google":
        covered = [_span(color) for color in surfaces["covered"]]
        revealed = [_span(color) for color in surfaces["revealed"]]
    elif style == "microsoft":
        covered = [_span(surfaces["covered_center"], surfaces["covered_rim"])]
        revealed = [_span(surfaces["revealed_center"], surfaces["revealed_rim"])]
        return covered, revealed, [_span(surfaces["flag_center"], surfaces["flag_rim"])]
    elif style == "windows7":
        covered = [_span(_blend_encoded(surfaces["dark"], "#000000", .14),
                         _blend_encoded(surfaces["light"], "#ffffff", .23))]
        revealed = [_span(_blend_encoded(surfaces["opened_dark"], surfaces["opened_edge"], .25),
                          _blend_encoded(surfaces["opened_light"], "#ffffff", .23))]
        return covered, revealed, covered + revealed
    else:
        raise ValueError(f"unsupported palette style: {style}")
    return covered, revealed, covered


def parity_separates_surfaces(style, surfaces):
    if style != "google":
        return True
    covered, revealed = surfaces["covered"], surfaces["revealed"]
    return (len(set(covered)) == len(set(revealed)) == 2
            and min(separation(a, b) for a in covered for b in revealed) >= MIN_GOOGLE_PARITY_SEPARATION)


def readability(style, surfaces, palette, digits):
    covered, revealed, flags = surface_spans(style, surfaces)
    mine, explosion = palette["mine_body"], palette["exploded_fill"]
    fill, ink = palette["flag_fill"], palette["flag_ink"]
    if style == "windows7":
        # Opened flags can overlap a metal mine or Flower Garden petals and center.
        flags += [_span(_blend_encoded(mine, "#000000", .45),
                        _blend_encoded(mine, "#ffffff", .65)), _span("#ce9417", "#f6c832")]
    return {
        "digits": min(ink_contrast(color, revealed) for color in digits),
        "question_mark": ink_contrast(palette["question_mark"], covered),
        "mine_body": ink_contrast(mine, revealed + [_span(explosion)]),
        "flag_components": contrast(luminance(fill), luminance(ink)),
        "flag_on_surfaces": _flag_contrast(fill, ink, flags),
        "wrong_flag_cross": ink_contrast(palette["wrong_flag_cross"], revealed + [_span(mine)]),
    }


def measure_palette(covered, revealed):
    return {"covered_luminance": luminance(covered), "revealed_luminance": luminance(revealed),
            "surface_separation": separation(covered, revealed)}


def validate_palette_record(record, style, settings):
    """Check the supported strong policy and the renderer settings saved for it."""
    fields = {"version", "requested_relationship", "realized_relationship", "digit_mode", "candidates",
              "covered_luminance", "revealed_luminance", "surface_separation"}
    if type(record) is not dict or set(record) != fields or record["version"] != PALETTE_VERSION:
        raise ValueError("invalid or unsupported strong palette provenance")
    if type(record["candidates"]) is not int or record["candidates"] < 1:
        raise ValueError("strong palette candidates must be a positive integer")
    try:
        palette = settings["palette_override"]
        effective = settings["effective_palette"]
        surfaces = effective["surfaces"]
        digits = settings["digit_palette"]
        covered, revealed = palette["covered"], palette["revealed"]
        symbols = {name: palette[name] for name in SYMBOL_ROLES}
        if effective["symbol_overrides"] != symbols or effective["question_mark"] != symbols["question_mark"]:
            raise ValueError("effective strong symbol colors disagree with palette_override")
        for color in (*palette.values(), *digits):
            rgb_channels(color)
        for color in surfaces.values():
            if isinstance(color, (tuple, list)):
                for variant in color:
                    rgb_channels(variant)
            else:
                rgb_channels(color)
        if style == "google":
            if (any(len(surfaces[role]) != 2 or surfaces[role][0] != palette[role]
                    or surfaces[role][1] == palette[role] for role in ("covered", "revealed"))
                    or any(surfaces[role.removesuffix("_alt")][1] != palette[role]
                           for role in ("covered_alt", "revealed_alt") if role in palette)
                    or ("boundary" in palette and surfaces["boundary"] != palette["boundary"])):
                raise ValueError("effective Google palette does not match the requested parity colors")
        if style in ("classic", "microsoft"):
            role = "face" if style == "classic" else "center"
            if any(surfaces[f"{key}_{role}"] != palette[key] for key in ("covered", "revealed")):
                raise ValueError("effective surfaces do not match palette_override")
        edge_keys = {
            "classic": {"covered_edge": "covered_edge", "revealed_edge": "revealed_edge"},
            "windows7": {"covered_edge": "edge", "revealed_edge": "opened_edge"},
            "microsoft": {"covered_edge": "covered_outline", "revealed_edge": "revealed_outline",
                          "flag_surface": "flag_center", "gap_background": "gap_background"},
            "google": {},
        }
        style_roles = {"google": {"covered_alt", "revealed_alt", "boundary"}}.get(style, set(edge_keys[style]))
        if set(palette) - {"covered", "revealed", *SYMBOL_ROLES} - style_roles:
            raise ValueError("strong palette contains unsupported style roles")
        if any(palette[key] != surfaces[resolved] for key, resolved in edge_keys[style].items() if key in palette):
            raise ValueError("effective style palette disagrees with an explicit override")
        if style == "windows7":
            stops = (
                ("dark", covered, "#000000", .24), ("light", covered, "#ffffff", .16),
                ("opened_dark", revealed, "#000000", .15), ("opened_light", revealed, "#ffffff", .13),
            )
            if any(surfaces[key] != _blend_encoded(base, tint, amount) for key, base, tint, amount in stops):
                raise ValueError("effective Windows 7 gradient stops disagree with the requested base colors")
        relationship = surface_relationship(covered, revealed)
        metrics = measure_palette(covered, revealed)
        scores = readability(style, surfaces, palette, digits)
    except (KeyError, IndexError, AttributeError, TypeError) as exc:
        raise ValueError("missing or malformed effective strong palette settings") from exc
    if relationship is None or record["requested_relationship"] != relationship or record["realized_relationship"] != relationship:
        raise ValueError("strong palette surface relationship disagrees with stored colors")
    for name, value in metrics.items():
        saved = record[name]
        if type(saved) not in (int, float) or not 0 <= saved <= 1 or not math.isclose(saved, value, abs_tol=1e-12):
            raise ValueError(f"strong palette {name} disagrees with stored colors")
    mode = "monochrome" if len(set(color.lower() for color in digits)) == 1 else "multicolor"
    if record["digit_mode"] != mode:
        raise ValueError("strong palette digit mode disagrees with digit colors")
    if not parity_separates_surfaces(style, surfaces):
        raise ValueError("strong palette checkerboard colors do not separate the two surfaces")
    if separation(palette["exploded_fill"], revealed) < MIN_EXPLOSION_SEPARATION or any(
        scores[name] < threshold for name, threshold in MIN_CONTRAST.items()
    ):
        raise ValueError("strong palette does not meet stored-color readability constraints")
