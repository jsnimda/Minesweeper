"""Projected metallic mine in the reference's 512-unit coordinate system."""

from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, degrees, radians, sin, sqrt

import numpy as np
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
    Cone(2, (255.8782851, 20.7484181), (255.17221, 76.9863652), (22.5, 9.9020616), 0.7193186,
         ((-32, 65), (-19, 88), (-9, 131), (0, 130), (9, 118), (19, 94), (32, 53)), 0),
    Cone(4, (430.1543934, 47.2579942), (370.8038081, 115.1809877), (32.875, 11.5361649), 41.1467094,
         ((-27, 63), (-14, 201), (-4, 224), (5, 219), (14, 150), (24, 98), (37, 57)), 0),
    Cone(7, (0.0, 304.0000001), (79.7070499, 286.9874281), (34.75, 12.9126424), 77.9516488,
         ((-32, 35), (-19, 86), (-9, 91), (0, 82), (9, 67), (19, 44), (32, 42)), 0),
    Cone(10, (208.0953646, 485.734905), (218.9166773, 428.9264906), (32.5, 9.913311), 10.7849426,
         ((-32, 44), (-19, 45), (-9, 54), (0, 59), (9, 60), (19, 48), (32, 37)), 0),
    Cone(12, (324.3093623, 503.1160913), (300.8185283, 419.7342199), (32.875, 12.7041097), -15.7339038,
         ((-32, 48), (-19, 58), (-9, 81), (0, 95), (9, 97), (19, 89), (32, 37)), 0),
    Cone(13, (442.8774685, 434.45825), (385.8864206, 379.0937613), (38.625, 8.6675923), -45.8294070,
         ((-32, 35), (-19, 60), (-9, 92), (0, 121), (9, 132), (19, 116), (32, 41)), 0),
    Cone(15, (507.2718925, 301.2897393), (421.9146319, 284.0721396), (34.125, 14.71161), -78.5957707,
         ((-32, 44), (-19, 72), (-9, 106), (0, 138), (9, 152), (19, 136), (32, 45)), 0),
    Cone(21, (72.0, 125.0), (131.8957226, 166.3644493), (19.25, 12.4566016), -55.3707415,
         ((-30, 48), (0, 100), (30, 56))),
)

SILHOUETTE_SPIKES = (
    Cone(1, (182.1400591, 0.6322032), (203.0952092, 74.3768259), (36.375, 10.418344), -15.8629415,
         ((-27, 39), (-14, 253), (-4, 255), (5, 207), (14, 98), (24, 62), (37, 42)), 0),
    Cone(3, (297.168016, 15.2000373), (283.4526035, 88.1120364), (37.125, 18.6220243), 10.6533667,
         ((-27, 76), (-14, 170), (-4, 249), (5, 220), (14, 134), (24, 76), (37, 42)), 24, shade_radius=93),
    Cone(5, (61.5163199, 65.3476573), (120.3280018, 122.0611842), (33.125, 8.7825747), -46.0404847,
         ((-37, 70), (-24, 144), (-14, 254), (-5, 255), (4, 168), (14, 69), (27, 40)), 0),
    Cone(6, (1.4881383, 195.3152603), (78.0928102, 211.970962), (36.5, 12.510582), -77.7334321,
         ((-38, 42), (-25, 64), (-15, 178), (-6, 255), (3, 235), (13, 102), (26, 35)), 0),
    Cone(8, (57.220741, 308.8861357), (118.558796, 290.4369852), (34.875, 23.6230499), 73.2598578,
         ((-46, 34), (-34, 45), (-22, 147), (-10, 255), (2, 255), (14, 109), (26, 52)), 12, shade_radius=85),
    Cone(9, (75.0808236, 446.3389703), (128.6497601, 387.2240955), (29.625, 7.6715326), 42.1823578,
         ((-32, 50), (-19, 79), (-9, 137), (0, 178), (9, 138), (19, 71), (32, 43)), 0),
    Cone(11, (247.6250997, 474.9913564), (249.2671112, 406.2573575), (35.125, 20.143482), 1.3684994,
         ((-36, 34), (-23, 62), (-13, 126), (-7, 209), (0, 255), (6, 255), (12, 253), (23, 100), (36, 49)), 15, shade_radius=88),
    Cone(14, (431.8567477, 375.2048873), (375.8583353, 336.0043818), (37.125, 22.8761424), -55.0068696,
         ((-31, 34), (-19, 65), (-8, 137), (1, 255), (7, 255), (13, 255), (22, 168), (33, 58), (41, 47)), 20, shade_radius=91),
    Cone(16, (508.0254074, 197.1223906), (427.8211717, 213.7521386), (34.375, 12.1816561), 78.2861301,
         ((-26, 41), (-13, 109), (-3, 245), (6, 255), (15, 215), (25, 49), (38, 50)), 0),
)

FRONT_SPIKES = (
    Cone(17, (149.9138614, 119.8529753), (183.3777773, 162.1014207), (35.375, 28.6172692), -38.3818467,
         ((0, 220), (30, 230), (45, 236), (60, 156), (75, 96), (90, 62), (115, 57), (180, 52), (270, 155), (360, 220)), 12, True, shade_radius=75),
    Cone(18, (353.6288638, 116.1226122), (322.9382881, 156.9535821), (32.875, 26.0803698), 36.9303337,
         ((0, 191), (75, 79), (90, 84), (105, 125), (120, 173), (135, 190), (150, 157), (165, 125), (180, 86), (270, 179), (360, 191)), 12, True, shade_radius=73),
    Cone(19, (326.0, 254.0000001), (301.8425309, 252.6763031), (35.125, 33.9509789), -86.8636416,
         ((0, 107), (45, 92), (75, 73), (105, 50), (135, 41), (165, 73), (180, 110), (210, 196), (225, 212), (255, 188), (300, 135), (360, 107)), 12, True, shade_radius=26),
    Cone(20, (189.0, 328.0), (207.6195643, 305.307406), (37.125, 34.4049981), 39.3693172,
         ((0, 64), (15, 46), (45, 43), (90, 34), (180, 49), (240, 47), (270, 102), (300, 197), (315, 196), (330, 136), (360, 64)), 12, True, shade_radius=20),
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


def _paint(shader):
    return skia.Paint(Shader=shader, AntiAlias=True)


def _cone_gradient(cone):
    x, y = cone.tip
    axis = 0 if cone.absolute_angles else degrees(atan2(cone.center[1]-y, cone.center[0]-x))
    angles, values = zip(*cone.bands)
    start = angles[0]
    stops = [(a-start)/360 for a in angles]
    if stops[-1] < 1:
        stops.append(1.)
        values += (values[0],)
    return values, stops, skia.Matrix.RotateDeg(axis + start, skia.Point(x, y))


def _base_shadow(cone):
    return _paint(skia.GradientShader.MakeRadial(
        skia.Point(*cone.tip), cone.shade_radius, [0, cone.base_shadow << 24], [0.25, 1.]))


def _reflections():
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
    return _paint(rim), _paint(glint)


_PATHS = {cone: silhouette(cone) for cone in REAR_SPIKES + SILHOUETTE_SPIKES + FRONT_SPIKES}
# Skia classifies convexity lazily, which can change antialiased pixels after a larger draw.
for path in _PATHS.values():
    path.isConvex()

_GRADIENTS = {cone: _cone_gradient(cone) for cone in _PATHS}
_BASE_SHADOWS = {cone: (_base_shadow(cone),) for cone in _PATHS if cone.base_shadow}
_REFLECTIONS = _reflections()
_SPHERE_VALUES = (224, 225, 166, 121, 73, 65)
_SPHERE_STOPS = (0., .21, .46, .62, .79, 1.)
_INTENSITIES = sorted(set(_SPHERE_VALUES).union(*(values for values, _, _ in _GRADIENTS.values())))
_LEVELS = np.array(_INTENSITIES)[:, None]


def _tones(body):
    # Interpolate through the selected midtone, retaining both tonal endpoints.
    rgb = np.array(list(bytes.fromhex(body.lstrip('#'))))
    channels = np.where(
        _LEVELS <= 146,
        rgb * _LEVELS / 146,
        rgb + (255 - rgb) * (_LEVELS - 146) / 109,
    )
    packed = np.rint(channels).astype(int) @ [65536, 256, 1]
    return dict(zip(_INTENSITIES, (0xff000000 + packed).tolist()))


def _cone_paints(cone, tones):
    values, stops, matrix = _GRADIENTS[cone]
    sweep = skia.GradientShader.MakeSweep(
        *cone.tip, [tones[v] for v in values], stops, localMatrix=matrix)
    return (_paint(sweep),) + _BASE_SHADOWS.get(cone, ())


def _sphere_paints(tones):
    primary = skia.GradientShader.MakeRadial(
        skia.Point(151, 165), 298, [tones[v] for v in _SPHERE_VALUES], _SPHERE_STOPS)
    return (_paint(primary),) + _REFLECTIONS


_GRAY = {v: skia.ColorSetRGB(v, v, v) for v in _INTENSITIES}
_NEUTRAL = {cone: _cone_paints(cone, _GRAY) for cone in _PATHS}
_SPHERE = _sphere_paints(_GRAY)


@lru_cache(maxsize=1)
def _colored_paints(body):
    tones = _tones(body)
    cones = {cone: _cone_paints(cone, tones) for cone in _PATHS}
    return cones, _sphere_paints(tones)


def draw_cone(canvas, cone, body=None):
    _draw_cone(canvas, cone, None if body is None else _colored_paints(body))


def _draw_cone(canvas, cone, resources):
    for paint in _NEUTRAL[cone] if resources is None else resources[0][cone]:
        canvas.drawPath(_PATHS[cone], paint)


def _shadow(path, origin, radius, opacity):
    fade = skia.GradientShader.MakeRadial(
        skia.Point(*origin), radius, [opacity << 24, 0], [0., 1.])
    return path, _paint(fade)


def _cast_shadows():
    # Offline sphere projections along the shared light direction.
    for start, control, end, return_control, opacity, softness in (
        ((110, 266), (173, 280), (123, 352), (92, 323), 40, 4),
        ((359, 320), (423, 276), (371, 353), (332, 374), 15, 4),
        ((195, 132), (215, 135), (226, 145), (202, 194), 90, 4),
        ((297, 137), (374, 123), (424, 192), (297, 224), 25, 4),
        ((302, 231), (352, 219), (366, 296), (278, 308), 30, 2),
        ((206, 280), (256, 276), (245, 354), (184, 345), 25, 3),
    ):
        path = skia.Path()
        path.moveTo(*start)
        path.quadTo(*control, *end)
        path.quadTo(*return_control, *start)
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


def _draw_sphere(canvas, resources=None):
    primary, *reflections = _SPHERE if resources is None else resources[1]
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
    resources = None if body is None else _colored_paints(body)
    for cone in REAR_SPIKES:
        _draw_cone(canvas, cone, resources)
    if layers >= 2:
        _draw_sphere(canvas, resources)
        canvas.save()
        canvas.clipPath(_BODY_CLIP, doAntiAlias=True)
        for path, paint in _CONTACT:
            canvas.drawPath(path, paint)
        canvas.restore()
    if layers >= 3:
        for cone in SILHOUETTE_SPIKES:
            _draw_cone(canvas, cone, resources)
    if layers >= 4:
        for cone in FRONT_SPIKES:
            _draw_cone(canvas, cone, resources)


def draw_shaded_mine(canvas, size, body):
    canvas.save()
    try:
        canvas.translate(size*11/96, size*11/96)
        factor = size*74/(96*512)
        canvas.scale(factor, factor)
        draw_layers(canvas, body)
    finally:
        canvas.restore()
