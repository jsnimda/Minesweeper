"""Projected metallic mine in the reference's 512-unit coordinate system."""

from dataclasses import dataclass
from math import atan2, cos, degrees, radians, sin, sqrt

import skia

BODY_CENTER = (253, 250)
BODY_RADIUS = 194


@dataclass(frozen=True)
class Cone:
    number: int
    tip: tuple
    center: tuple
    radii: tuple
    rotation: float
    # Clockwise degrees relative to the tip-to-base axis, and neutral intensity.
    bands: tuple
    base_shadow: int = 0
    absolute_angles: bool = False
    shade_radius: int = 0


REAR_SPIKES = (
    Cone(2, (256, 21), (250, 85), (22, 9), 0,
         ((-32, 65), (-19, 88), (-9, 115), (0, 135), (9, 108), (19, 67), (32, 53)), 0),
    Cone(4, (431, 48), (370, 113), (33, 12), 40,
         ((-27, 63), (-14, 200), (-4, 225), (5, 216), (14, 140), (24, 98), (37, 57)), 0),
    Cone(7, (0, 304), (85, 290), (30, 12), 80,
         ((-32, 35), (-19, 86), (-9, 88), (0, 79), (9, 70), (19, 64), (32, 42)), 0),
    Cone(10, (211, 485), (215, 417), (26, 10), 0,
         ((-32, 44), (-19, 62), (-9, 56), (0, 62), (9, 58), (19, 48), (32, 37)), 0),
    Cone(12, (323, 504), (300, 421), (36, 12), -15,
         ((-32, 48), (-19, 60), (-9, 85), (0, 99), (9, 96), (19, 78), (32, 37)), 0),
    Cone(13, (442, 435), (385, 380), (35, 12), -45,
         ((-32, 35), (-19, 66), (-9, 96), (0, 125), (9, 129), (19, 106), (32, 41)), 0),
    Cone(15, (507, 302), (422, 283), (34, 12), -80,
         ((-32, 44), (-19, 74), (-9, 107), (0, 139), (9, 152), (19, 131), (32, 45)), 0),
    Cone(21, (72, 125), (133, 155), (24, 10), -60,
         ((-30, 48), (0, 100), (30, 56))),
)

SILHOUETTE_SPIKES = (
    Cone(1, (183, 0), (202, 73), (36, 13), -18,
         ((-27, 67), (-14, 249), (-4, 255), (5, 204), (14, 95), (24, 54), (37, 42)), 0),
    Cone(3, (296, 16), (281, 93), (35, 15), 12,
         ((-27, 56), (-14, 166), (-4, 248), (5, 232), (14, 129), (24, 60), (37, 42)), 24, shade_radius=93),
    Cone(5, (63, 64), (116, 123), (30, 13), -43,
         ((-37, 70), (-24, 144), (-14, 253), (-5, 255), (4, 157), (14, 69), (27, 40)), 0),
    Cone(6, (1, 197), (78, 213), (34, 13), 101,
         ((-38, 42), (-25, 62), (-15, 168), (-6, 255), (3, 238), (13, 120), (26, 45)), 0),
    Cone(8, (58, 311), (121, 289), (34, 20), 65,
         ((-46, 34), (-34, 51), (-22, 147), (-10, 255), (2, 246), (14, 108), (26, 54)), 12, shade_radius=85),
    Cone(9, (76, 447), (122, 393), (30, 13), 40,
         ((-32, 50), (-19, 74), (-9, 136), (0, 177), (9, 138), (19, 71), (32, 43)), 0),
    Cone(11, (248, 475), (249, 404), (36, 18), 0,
         ((-36, 34), (-23, 61), (-13, 123), (-7, 204), (0, 255), (6, 255), (12, 253), (23, 108), (36, 49)), 15, shade_radius=88),
    Cone(14, (432, 375), (371, 334), (37, 18), -55,
         ((-31, 32), (-19, 62), (-8, 126), (1, 246), (7, 255), (13, 255), (22, 176), (33, 58), (41, 47)), 20, shade_radius=91),
    Cone(16, (508, 197), (428, 214), (35, 13), 79,
         ((-26, 40), (-13, 109), (-3, 242), (6, 255), (15, 216), (25, 60), (38, 50)), 0),
)

FRONT_SPIKES = (
    Cone(17, (151, 119), (181, 161), (36, 29), 28,
         ((0, 221), (30, 232), (45, 228), (60, 166), (75, 110), (90, 82), (115, 57), (180, 52), (270, 155), (360, 221)), 12, True, shade_radius=75),
    Cone(18, (352, 116), (322, 156), (31, 29), -32,
         ((0, 191), (75, 79), (90, 106), (105, 137), (120, 175), (135, 185), (150, 161), (165, 91), (180, 86), (270, 179), (360, 191)), 12, True, shade_radius=73),
    Cone(19, (326, 249), (302, 252), (35, 36), -10,
         ((0, 130), (45, 112), (75, 87), (105, 51), (135, 49), (165, 98), (180, 134), (210, 196), (225, 203), (255, 186), (300, 155), (360, 130)), 12, True, shade_radius=26),
    Cone(20, (189, 328), (208, 304), (37, 36), -37,
         ((0, 70), (15, 48), (45, 43), (90, 34), (180, 49), (240, 45), (270, 109), (300, 195), (315, 189), (330, 142), (360, 70)), 12, True, shade_radius=20),
)


def silhouette(cone):
    """Build the hull in unit-circle space, then restore the projected ellipse."""
    rx, ry = cone.radii
    if min(rx, ry) <= 0:
        raise ValueError("Cone base radii must be positive")
    cx, cy = cone.center
    angle = radians(cone.rotation)
    c, s = cos(angle), sin(angle)
    dx, dy = cone.tip[0] - cx, cone.tip[1] - cy
    x, y = (c*dx + s*dy)/rx, (c*dy - s*dx)/ry
    d2 = x*x + y*y
    path = skia.Path()
    if d2 <= 1 + 1e-8:
        path.addCircle(0, 0, 1)
    else:
        direction = degrees(atan2(y, x))
        half = degrees(atan2(sqrt(d2 - 1), 1))
        path.moveTo(x, y)
        path.arcTo(skia.Rect.MakeLTRB(-1, -1, 1, 1), direction + half,
                   360 - 2*half, False)
        path.close()
    path.transform(skia.Matrix.MakeAll(c*rx, -s*ry, cx, s*rx, c*ry, cy, 0, 0, 1))
    return path


def _tone(value, body):
    if body is None:
        return skia.ColorSetRGB(value, value, value)
    # Interpolate through the selected midtone, retaining both tonal endpoints.
    channels = bytes.fromhex(body.lstrip('#'))
    if value <= 146:
        return skia.ColorSetRGB(*(round(v*value/146) for v in channels))
    return skia.ColorSetRGB(*(round(v + (255-v)*(value-146)/109) for v in channels))


def _paint(shader):
    return skia.Paint(Shader=shader, AntiAlias=True)


def _cone_paints(cone, body):
    x, y = cone.tip
    axis = 0 if cone.absolute_angles else degrees(atan2(cone.center[1]-y, cone.center[0]-x))
    angles, values = zip(*cone.bands)
    start = angles[0]
    stops = [(a-start)/360 for a in angles]
    colors = [_tone(v, body) for v in values]
    if stops[-1] < 1:
        stops.append(1.)
        colors.append(colors[0])
    sweep = skia.GradientShader.MakeSweep(
        x, y, colors, stops, localMatrix=skia.Matrix.RotateDeg(axis + start, skia.Point(x, y)))
    paints = [_paint(sweep)]
    if cone.base_shadow:
        paints.append(_paint(skia.GradientShader.MakeRadial(
            skia.Point(x, y), cone.shade_radius, [0, cone.base_shadow << 24], [0.25, 1.])))
    return paints


def _sphere_paints(body):
    primary = skia.GradientShader.MakeRadial(
        skia.Point(151, 165), 298, [_tone(v, body) for v in (224, 225, 166, 121, 73, 65)],
        [0., .21, .46, .62, .79, 1.])
    rim = skia.GradientShader.MakeRadial(
        skia.Point(247, 236), 225,
        [(alpha << 24) | 0xffffff for alpha in (0, 0, 65, 135, 193, 163, 112, 70)],
        [distance / 225 for distance in (0, 150, 174, 187, 196, 201, 209, 225)])
    reflection_direction = skia.GradientShader.MakeLinear(
        [skia.Point(45, 390), skia.Point(330, 330)], [0x00ffffff, 0xffffffff])
    rim = skia.Shaders.Blend(skia.BlendMode.kModulate, rim, reflection_direction)
    glint = skia.GradientShader.MakeRadial(
        skia.Point(*BODY_CENTER), BODY_RADIUS,
        [(alpha << 24) | 0xffffff for alpha in (0, 3, 9, 15, 20, 22, 25, 28, 25, 20, 11, 5)],
        [0., .920, .940, .950, .960, .965, .970, .980, .985, .990, .995, 1.])
    direction = skia.GradientShader.MakeLinear(
        [skia.Point(116, 113), skia.Point(390, 387)], [0x18ffffff, 0xd0ffffff])
    glint = skia.Shaders.Blend(skia.BlendMode.kModulate, glint, direction)
    return [_paint(primary), _paint(rim), _paint(glint)]


_PATHS = {cone: silhouette(cone) for cone in REAR_SPIKES + SILHOUETTE_SPIKES + FRONT_SPIKES}
_NEUTRAL = {cone: _cone_paints(cone, None) for cone in _PATHS}
_SPHERE = _sphere_paints(None)


def draw_cone(canvas, cone, body=None):
    for paint in _NEUTRAL[cone] if body is None else _cone_paints(cone, body):
        canvas.drawPath(_PATHS[cone], paint)


def _shadow(path, origin, radius, opacity):
    fade = skia.GradientShader.MakeRadial(
        skia.Point(*origin), radius, [opacity << 24, 0], [0., 1.])
    return path, _paint(fade)


def _cast_shadows():
    # Offline sphere projections. Close each footprint beneath its attachment.
    for start, control, end, return_control, opacity, softness in (
        ((142, 277), (161, 311), (149, 343), (100, 365), 26, 4),
        ((398, 311), (385, 339), (359, 366), (327, 340), 86, 4),
        ((195, 132), (215, 135), (226, 145), (202, 194), 86, 4),
        ((335, 134), (353, 166), (377, 210), (327, 193), 26, 4),
        ((328, 232), (337, 251), (340, 268), (303, 295), 80, 2),
        ((232, 278), (246, 299), (246, 337), (211, 343), 35, 3),
    ):
        path = skia.Path()
        path.moveTo(*start)
        path.quadTo(*control, *end)
        path.quadTo(*return_control, start[0] - 32, start[1] + 12)
        path.close()
        paint = skia.Paint(Color=opacity << 24, AntiAlias=True)
        paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.BlurStyle.kNormal_BlurStyle, softness))
        yield path, paint


def _contact_shadow(cone):
    x, y = cone.center
    rx, ry = cone.radii
    path = skia.Path()
    path.addOval(skia.Rect.MakeLTRB(-rx-5, -ry-6, rx+5, ry+6))
    path.transform(skia.Matrix.RotateDeg(cone.rotation))
    path.offset(x+2, y+4)
    return _shadow(path, (x+2, y+4), max(rx, ry)+8, 72)


_CAST = tuple(_cast_shadows())
_CONTACT = tuple(_contact_shadow(cone) for cone in _PATHS if cone.number in (11, 14))
_BODY_CLIP = skia.Path()
_BODY_CLIP.addCircle(*BODY_CENTER, BODY_RADIUS)


def _draw_sphere(canvas, body=None):
    primary, *reflections = _SPHERE if body is None else _sphere_paints(body)
    canvas.drawCircle(*BODY_CENTER, BODY_RADIUS, primary)
    _draw_shadows(canvas, contacts=False)
    for paint in reflections:
        canvas.drawCircle(*BODY_CENTER, BODY_RADIUS, paint)


def _draw_shadows(canvas, *, contacts=True):
    canvas.save()
    try:
        canvas.clipPath(_BODY_CLIP, doAntiAlias=True)
        for path, paint in _CAST:
            canvas.drawPath(path, paint)
        if contacts:
            for path, paint in _CONTACT:
                canvas.drawPath(path, paint)
    finally:
        canvas.restore()


def draw_layers(canvas, body=None, layers=4):
    """Draw the first N layers in reference coordinates."""
    for cone in REAR_SPIKES:
        draw_cone(canvas, cone, body)
    if layers >= 2:
        _draw_sphere(canvas, body)
        canvas.save()
        canvas.clipPath(_BODY_CLIP, doAntiAlias=True)
        for path, paint in _CONTACT:
            canvas.drawPath(path, paint)
        canvas.restore()
    if layers >= 3:
        for cone in SILHOUETTE_SPIKES:
            draw_cone(canvas, cone, body)
    if layers >= 4:
        for cone in FRONT_SPIKES:
            draw_cone(canvas, cone, body)


def draw_shaded_mine(canvas, size, body):
    canvas.save()
    try:
        canvas.translate(size*11/96, size*11/96)
        factor = size*74/(96*512)
        canvas.scale(factor, factor)
        draw_layers(canvas, body)
    finally:
        canvas.restore()
