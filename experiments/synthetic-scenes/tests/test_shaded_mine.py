"""Projected geometry and production rendering of the metallic mine."""

import subprocess
import sys
from dataclasses import replace
from math import cos, hypot, radians, sin, sqrt

import pytest
import skia

from synthetic_scenes.minesweeper import shaded_mine as metal
from synthetic_scenes.minesweeper.board import CellState
from synthetic_scenes.minesweeper.renderer import render_visual_board
from synthetic_scenes.minesweeper.symbols import draw_mine


@pytest.mark.parametrize("distance", [0, 9, 10, 10.00000001, 20])
def test_rotated_ellipse_hull(distance):
    cone = metal.Cone(0, (50, 50 + distance), (50, 50), (10, 4), 90, ())
    path = metal.silhouette(cone)
    bounds = path.computeTightBounds()
    assert bounds.top() == pytest.approx(40)
    assert bounds.bottom() == pytest.approx(50 + max(10, distance))
    assert path.contains(50, 50)
    assert not path.contains(55, 50)
    if distance == 20:
        assert path.contains(51, 65)
        assert not path.contains(52, 65)
    with pytest.raises(ValueError):
        metal.silhouette(replace(cone, radii=(0, 4)))


@pytest.mark.parametrize("cone", metal._PATHS, ids=lambda cone: str(cone.number))
def test_spherical_attachment_and_tangents(cone):
    cx, cy = metal.BODY_CENTER
    dx, dy = cone.center[0] - cx, cone.center[1] - cy
    tx, ty = cone.tip[0] - cx, cone.tip[1] - cy
    a, b = cone.radii
    assert 0 < b <= a < metal.BODY_RADIUS
    h = sqrt(metal.BODY_RADIUS**2 - a**2)
    d = hypot(dx, dy)
    assert 0 < d < h
    assert b == pytest.approx(a * sqrt(1 - (d / h)**2))
    angle = radians(cone.rotation)
    assert dx*cos(angle) + dy*sin(angle) == pytest.approx(0, abs=1e-6)
    assert dx*ty - dy*tx == pytest.approx(0, abs=1e-4)
    assert dx*tx + dy*ty > d*d

    path = metal._PATHS[cone]
    assert path is metal._PATHS[cone]
    assert path.serialize().bytes() == metal.silhouette(cone).serialize().bytes()
    # A foreshortened cone with an interior apex has a complete elliptical hull.
    if hypot(tx, ty) - d <= b:
        assert path.contains(*cone.tip)
        assert path.contains(*cone.center)
        assert path.countPoints() == 9
        return

    points = path.getPoints()
    for point in (points[1], points[-1]):
        x, y = point.x() - cone.center[0], point.y() - cone.center[1]
        u = (x*cos(angle) + y*sin(angle))/a
        v = (y*cos(angle) - x*sin(angle))/b
        assert u*u + v*v == pytest.approx(1, abs=1e-5)
        assert abs(v) * (hypot(tx, ty) - d)/b == pytest.approx(1, abs=1e-4)


def test_cone_pixels_independent_of_draw_order():
    # Earlier geometry tests can classify Skia paths in this process.
    subprocess.run([sys.executable, "-c", """
import skia
from synthetic_scenes.minesweeper import shaded_mine as metal

cone = metal.REAR_SPIKES[0]
path = metal._PATHS[cone]
geometry = path.serialize().bytes()

def pixels(body, small=True):
    surface = skia.Surface(512, 512)
    canvas = surface.getCanvas()
    canvas.clear(0xffffffff)
    if small:
        # Board 44, row 5, column 6.
        canvas.setMatrix(skia.Matrix.MakeAll(
            0.04770822450518608, 0.0067049539647996426, 206.07022094726562,
            -0.006369706243276596, 0.04532281309366226, 176.8280029296875,
            0, 0, 1))
    metal.draw_cone(canvas, cone, body)
    return surface.makeImageSnapshot().toarray().tobytes()

colors = ("#476890", None, "#ff0000")
initial = {body: pixels(body) for body in colors}
for body in colors:
    assert pixels(body) == initial[body]
pixels(colors[0], small=False)
for body in reversed(colors):
    assert pixels(body) == initial[body], body
assert path.serialize().bytes() == geometry
"""], check=True)


def test_cone_inventory():
    assert sorted(c.number for c in metal._PATHS) == list(range(1, 22))


def render(size, **options):
    surface = skia.Surface(size, size)
    canvas = surface.getCanvas()
    canvas.clear(0)
    draw_mine(canvas, 0, 0, size, "windows7", design="shaded", **options)
    return surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)


@pytest.mark.parametrize("size", [8, 10, 12, 16, 24, 32, 48, 64, 512])
def test_native_extent(size):
    y, x = render(size)[:, :, 3].nonzero()
    for coords in (x, y):
        assert coords.min() >= int(size*11/96)
        assert coords.max() < size*85/96
        assert coords.max() - coords.min() > size*.55


def test_palette_and_transforms():
    original = render(96)
    tinted = render(96, body="#476890")
    assert (tinted[:, :, 3] == original[:, :, 3]).all()
    assert tinted[:, :, 2].sum() > tinted[:, :, 0].sum()
    for options in (dict(scale=.8), dict(sx=.8), dict(sy=.8), dict(rotation=25),
                    dict(flip=True), dict(dx=.05), dict(dy=-.05)):
        assert (render(96, **options) != original).any()


@pytest.mark.parametrize("state", [CellState.MINE, CellState.EXPLODED_MINE,
                                  CellState.WRONG_FLAG, CellState.FLAG_ON_MINE])
def test_compound_states(state):
    def board(design):
        return render_visual_board([[state]], style="windows7", cell_size=48, mine_design=design)[0]
    assert board("shaded").tobytes() != board("circle").tobytes()


@pytest.mark.parametrize("body", [None, "#476890"])
def test_shadows_stay_inside_sphere(body):
    surface = skia.Surface(512, 512)
    canvas = surface.getCanvas()
    canvas.clear(0)
    metal._draw_sphere(canvas, None if body is None else metal._colored_paints(body))
    before = surface.makeImageSnapshot().toarray()
    metal._draw_shadows(canvas, contacts=False)
    cast = surface.makeImageSnapshot().toarray()
    metal._draw_shadows(canvas)
    complete = surface.makeImageSnapshot().toarray()
    outside = before[:, :, 3] == 0
    assert (cast[outside] == before[outside]).all()
    assert (complete[outside] == before[outside]).all()
    assert (cast != before).any()
    assert (complete != cast).any()


@pytest.mark.parametrize("body", ["#000000", "#ffffff", "#ff00ff", "#476890"])
def test_gradient_tones(body):
    rgb = bytes.fromhex(body[1:])
    for value, color in metal._tones(body).items():
        expected = [
            round(v * value / 146) if value <= 146 else round(v + (255-v)*(value-146)/109)
            for v in rgb
        ]
        assert color == skia.ColorSetRGB(*expected)


def test_only_invariant_paints_are_shared():
    tones = metal._tones("#476890")
    for cone, neutral in metal._NEUTRAL.items():
        first = metal._cone_paints(cone, tones)
        second = metal._cone_paints(cone, tones)
        assert first[0] is not second[0]
        assert first[1:] == second[1:] == neutral[1:]
    first = metal._sphere_paints(tones)
    second = metal._sphere_paints(tones)
    assert first[0] is not second[0]
    assert first[1:] == second[1:] == metal._SPHERE[1:]


@pytest.fixture
def clean_caches():
    from synthetic_scenes.minesweeper.drawing import color

    color.cache_clear()
    metal._colored_paints.cache_clear()
    yield
    color.cache_clear()
    metal._colored_paints.cache_clear()


def test_colored_paint_reuse(clean_caches):
    cache = metal._colored_paints
    body = "#476890"
    first = cache(body)
    canvas = skia.Surface(512, 512).getCanvas()
    metal.draw_cone(canvas, metal.REAR_SPIKES[0], body)
    metal.draw_layers(canvas, body, layers=2)
    info = cache.cache_info()
    assert (info.hits, info.misses, info.maxsize, info.currsize) == (2, 1, 1, 1)
    metal.draw_layers(canvas)
    metal.draw_cone(canvas, metal.REAR_SPIKES[0])
    assert cache.cache_info() == info
    assert cache(body) is first
    assert cache("#ff0000") is not first
    assert cache(body) is not first
    assert cache.cache_info().misses == 3


@pytest.mark.parametrize("layers", [None, 1, 2, 3, 4])
def test_cached_pixels_after_color_changes(clean_caches, layers):
    def pixels(body):
        surface = skia.Surface(512, 512)
        canvas = surface.getCanvas()
        canvas.clear(0)
        if layers is None:
            metal.draw_cone(canvas, metal.REAR_SPIKES[0], body)
        else:
            metal.draw_layers(canvas, body, layers)
        return surface.makeImageSnapshot().toarray().tobytes()

    body = "#476890"
    expected = pixels(body)
    assert pixels(body) == expected
    assert pixels(None) != expected
    assert pixels(body) == expected
    assert pixels("#ff0000") != expected
    assert pixels(body) == expected


def test_color_cache(clean_caches):
    from synthetic_scenes.minesweeper.drawing import color

    for value in ("#aBcDEF", "abcdef", "##ab cd ef", "abcdef80"):
        assert color(value) == color.__wrapped__(value)
        assert color(value) == skia.Color(*bytes.fromhex(value.lstrip("#")))
    assert color.cache_info().hits == 4
    for value in ("#xyz", "#123", "", "ff"):
        with pytest.raises((ValueError, TypeError)) as original:
            color.__wrapped__(value)
        with pytest.raises(type(original.value)) as cached:
            color(value)
        assert cached.value.args == original.value.args
    for index in range(513):
        assert color(f"#{index:06x}") == skia.Color(0, index >> 8, index & 255)
    assert color.cache_info().maxsize == color.cache_info().currsize == 512
