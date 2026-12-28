"""Projected geometry and production rendering of the metallic mine."""

from dataclasses import replace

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
    metal._draw_sphere(canvas, body)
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
