"""Default symbol options and Windows 7 mine-design precedence."""

import numpy as np
import pytest

from synthetic_scenes.minesweeper import renderer
from synthetic_scenes.minesweeper.board import CellState, generate_game
from synthetic_scenes.minesweeper.game_region import render_game_region
from synthetic_scenes.minesweeper.regions import windows7
from synthetic_scenes.schema import GameAppearance


@pytest.mark.parametrize("style", ["classic", "windows7", "microsoft", "google", "flat", "rounded"])
@pytest.mark.usefixtures("prepared_fonts")
def test_default_transforms_are_forwarded_and_defaults_unchanged(monkeypatch, style):
    game = generate_game(gameplay_options={"starting_marker_probability": 0}, rows=1, columns=2, mine_count=0, seed=3)
    cells = np.array([[CellState.FLAG, CellState.MINE]])
    baseline, metadata = renderer.render_board(game, style=style, visible_cells=cells)
    same, same_metadata = renderer.render_board(
        game, style=style, visible_cells=cells, flag_scale=1.0, mine_scale=1.0,
    )
    assert baseline.tobytes() == same.tobytes()
    assert metadata == same_metadata
    seen = {}
    original_flag, original_mine = renderer._draw_resolved_flag, renderer._draw_resolved_mine

    def flag(*args, **kwargs):
        seen["flag"] = kwargs
        return original_flag(*args, **kwargs)

    def mine(*args, **kwargs):
        seen["mine"] = kwargs
        return original_mine(*args, **kwargs)

    monkeypatch.setattr(renderer, "_draw_resolved_flag", flag)
    monkeypatch.setattr(renderer, "_draw_resolved_mine", mine)
    _, changed = renderer.render_board(
        game, style=style, visible_cells=cells, flag_dx=.3, mine_scale=1.2,
    )
    assert seen["flag"]["dx"] == .3
    assert seen["mine"]["scale"] == 1.2
    assert seen["mine"]["uses_default_design"] is True
    assert changed["style_parameters"]["flag_dx"] == .3
    assert changed["style_parameters"]["mine_scale"] == 1.2


@pytest.mark.parametrize("style,base", [
    ("classic", "stepped"), ("windows7", "stepped"), ("microsoft", "none"),
    ("google", "rounded"), ("flat", "rounded"), ("rounded", "rounded"),
])
@pytest.mark.usefixtures("prepared_fonts")
def test_default_flag_base_override_and_validation(monkeypatch, style, base):
    game = generate_game(gameplay_options={"starting_marker_probability": 0}, rows=1, columns=1, mine_count=0, seed=5)
    seen = []
    original = renderer._draw_resolved_flag

    def flag(*args, **kwargs):
        seen.append(kwargs["base"])
        return original(*args, **kwargs)

    monkeypatch.setattr(renderer, "_draw_resolved_flag", flag)
    renderer.render_board(game, style=style, flag_base=base, visible_cells=np.array([[CellState.FLAG]]))
    assert seen == [base]
    invalid = "rounded" if style in ("classic", "windows7") else "stepped"
    with pytest.raises(ValueError):
        GameAppearance(style=style, flag_base=invalid)
    with pytest.raises(ValueError):
        renderer.render_board(game, style=style, flag_base=invalid)


@pytest.mark.parametrize("variant,design,expected", [
    ("classic", None, "mine"), ("flower", None, "flower"),
    ("flower", "circle", "mine"), ("classic", "flower", "flower"),
])
@pytest.mark.usefixtures("prepared_fonts")
def test_windows7_counter_uses_effective_mine_design(monkeypatch, variant, design, expected):
    game = generate_game(gameplay_options={"starting_marker_probability": 0}, rows=2, columns=2, mine_count=1, seed=2)
    icons = []
    original = windows7.draw_control_icon

    def draw_icon(canvas, box, kind):
        icons.append(kind)
        return original(canvas, box, kind)

    monkeypatch.setattr(windows7, "draw_control_icon", draw_icon)
    _, metadata = render_game_region(game, style="windows7", mine_variant=variant, mine_design=design)
    assert icons == ["clock", expected]
    assert metadata["style_parameters"]["mine_variant"] == ("flower" if expected == "flower" else "classic")


@pytest.mark.usefixtures("prepared_fonts")
def test_default_transform_draws_after_all_surfaces(monkeypatch):
    game = generate_game(gameplay_options={"starting_marker_probability": 0}, rows=1, columns=2, mine_count=0, seed=4)
    events = []
    original_surface = renderer.classic.draw_surface
    original_content = renderer._draw_content

    def surface(*args, **kwargs):
        events.append("surface")
        return original_surface(*args, **kwargs)

    def content(*args, **kwargs):
        events.append("content")
        return original_content(*args, **kwargs)

    monkeypatch.setattr(renderer.classic, "draw_surface", surface)
    monkeypatch.setattr(renderer, "_draw_content", content)
    renderer.render_board(
        game, visible_cells=np.array([[CellState.FLAG, CellState.HIDDEN]]), flag_dx=.6,
    )
    assert events == ["surface", "surface", "content", "content"]


@pytest.mark.parametrize("style", ["classic", "microsoft", "google", "flat", "rounded"])
@pytest.mark.usefixtures("prepared_fonts")
def test_explicit_flower_preserves_non_windows7_variant_metadata(style):
    game = generate_game(gameplay_options={"starting_marker_probability": 0}, rows=1, columns=1, mine_count=0, seed=5)
    _, metadata = renderer.render_board(game, style=style, mine_design="flower")
    assert metadata["style_parameters"]["mine_variant"] == "classic"
    assert metadata["style_parameters"]["mine_design"] == "flower"


@pytest.mark.parametrize("style", ["classic", "windows7", "microsoft", "google", "flat", "rounded"])
@pytest.mark.usefixtures("prepared_fonts")
def test_surface_dispatch_only_measures_windows7_opened_neighbors(monkeypatch, style):
    game = generate_game(gameplay_options={"starting_marker_probability": 0}, rows=1, columns=2, mine_count=0, seed=7)
    cells = np.array([[CellState.HIDDEN, 0]])
    calls = []
    original = renderer._neighbors

    def neighbors(opened, row, col):
        calls.append((row, col))
        return original(opened, row, col)

    monkeypatch.setattr(renderer, "_neighbors", neighbors)
    renderer.render_board(game, style=style, visible_cells=cells)
    assert calls == ([(0, 1)] if style == "windows7" else [])
    if style == "windows7":
        calls.clear()
        renderer.render_board(game, style=style, visible_cells=cells, windows7_covered_shadow=False)
        assert calls == []
