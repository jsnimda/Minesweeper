import math
from functools import cache
from pathlib import Path

import skia

from ..assets.fonts.google import DESTINATION, FONT_FAMILIES


WGHT = int.from_bytes(b"wght", "big")


def make_font(face, size):
    """Create a fresh outline font with a shared rasterization policy.

    Disable hinting to preserve glyph geometry under nonuniform transforms,
    including on the FreeType backend. Use outlines and allow fractional
    origins on both axes without baseline snapping. Callers select edging.
    """
    font = skia.Font(face, size)
    font.setHinting(skia.FontHinting.kNone)
    font.setEmbeddedBitmaps(False)
    font.setSubpixel(True)
    font.setBaselineSnap(False)
    return font


def tight_glyph_bounds(font, char):
    """Return the required glyph's vector bounds relative to its drawing origin."""
    glyph = font.unicharToGlyph(ord(char))
    path = font.getPath(glyph) if glyph else None
    if path is None or path.isEmpty():
        raise ValueError(f"No outline for required glyph {char!r}")
    rect = path.computeTightBounds()
    bounds = rect.left(), rect.top(), rect.right(), rect.bottom()
    left, top, right, bottom = bounds
    if not all(math.isfinite(v) for v in bounds) or right <= left or bottom <= top:
        raise ValueError(f"Invalid outline bounds for required glyph {char!r}")
    return bounds


def _axes(face):
    try:
        axes = face.getVariationDesignParameters()
    except RuntimeError as exc:
        if "Likely no parameter" not in str(exc):
            raise
        return []
    if axes is None:
        raise ValueError("Skia could not inspect variation axes")
    return axes


def _position(face, count):
    try:
        coordinates = face.getVariationDesignPosition()
    except TypeError:
        coordinates = face.getVariationDesignPosition(count)
    if hasattr(coordinates, "coordinates"):
        coordinates = coordinates.coordinates
    if coordinates is None:
        raise ValueError("Skia could not report variation coordinates")
    values = {coordinate.axis: coordinate.value for coordinate in coordinates}
    if len(values) != count:
        raise ValueError("Skia returned incomplete variation coordinates")
    return values


def local_font_path(family):
    for categories in FONT_FAMILIES.values():
        for families in categories.values():
            for name, path in families.items():
                if family == name or family == Path(path).name:
                    return DESTINATION / Path(path).name
    return None


@cache
def _local_faces(directory):
    faces = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in (".ttf", ".otf") or "italic" in path.name.lower():
            continue
        face = skia.Typeface.MakeFromFile(str(path))
        if face is None:
            raise ValueError(f"Cannot load font file: {path}")
        if face.fontStyle().slant() != skia.FontStyle.kUpright_Slant:
            continue
        faces.append((face, _axes(face)))
    if not faces:
        raise FileNotFoundError(f"No upright font files in {directory}")
    return faces


def _weight_axis(axes):
    return next((axis for axis in axes if axis.tag == WGHT), None)


@cache
def _local_weight(directory, weight):
    for face, axes in _local_faces(directory):
        axis = _weight_axis(axes)
        if axis is None:
            if face.fontStyle().weight() == weight:
                return face
            continue
        if not axis.min <= weight <= axis.max:
            continue
        expected = {item.tag: getattr(item, "def") for item in axes}
        expected[WGHT] = weight
        position_type = skia.FontArguments.VariationPosition
        coordinates = position_type.Coordinates([
            position_type.Coordinate(tag, value) for tag, value in expected.items()
        ])
        arguments = skia.FontArguments()
        arguments.setVariationDesignPosition(position_type(coordinates))
        selected = face.makeClone(arguments)
        if selected is None:
            raise ValueError(f"Cannot instantiate {directory.name} weight {weight}")
        actual = _position(selected, len(axes))
        if any(tag not in actual or abs(actual[tag] - value) > 1e-4
               for tag, value in expected.items()):
            raise ValueError(f"Unexpected variation coordinates: {actual}; expected {expected}")
        return selected
    return None


def local_typeface_for(family, bold=False):
    directory = local_font_path(family)
    if directory is None:
        raise ValueError(f"Unknown local font family: {family}")
    return _local_weight(directory, 700 if bold else 400)


def has_bold(family):
    return local_typeface_for(family, bold=True) is not None


@cache
def typeface_for(family, bold=True):
    directory = local_font_path(family)
    if directory is None:
        raise ValueError(f"Unknown local font family: {family}")
    weight = 700 if bold else 400
    face = _local_weight(directory, weight)
    if face is None:
        raise ValueError(f"{family} does not support weight {weight}")
    return face



def resolved_weight(face):
    return resolved_font_metadata(face)[0]


def resolved_font_metadata(face):
    axes = _axes(face)
    weight = face.fontStyle().weight()
    if not axes:
        return weight, "static"
    return _position(face, len(axes)).get(WGHT, weight), "variable"
