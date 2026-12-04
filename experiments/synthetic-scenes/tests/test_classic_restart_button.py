"""Classic restart expressions and their game-region geometry."""
import numpy as np
import pytest
import skia

from synthetic_scenes.image_conversion import image_to_pillow
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.controls import classic_bevel, smiley
from synthetic_scenes.minesweeper.geometry import measure_game_region, region_layout
from synthetic_scenes.minesweeper.renderer import STYLES, render_board, render_game_region
from synthetic_scenes.minesweeper.styles.classic import THEMES


def button_image(status, size, zoom=1.0):
    surface = skia.Surface(size, size)
    smiley(surface.getCanvas(), (0, 0, size, size), status, THEMES["default"], zoom=zoom)
    return image_to_pillow(surface.makeImageSnapshot())


def test_expressions_and_shared_smile():
    buttons = {status: button_image(status, 240) for status in ("new", "active", "won", "lost")}
    assert buttons["new"].tobytes() == buttons["active"].tobytes()
    assert buttons["new"].tobytes() != buttons["won"].tobytes()
    assert buttons["new"].tobytes() != buttons["lost"].tobytes()
    assert buttons["won"].tobytes() != buttons["lost"].tobytes()
    # This crop includes both mouth paths and excludes the eyes and lenses.
    mouth_bounds = (82, 130, 158, 168)
    mouths = {status: button.crop(mouth_bounds).tobytes() for status, button in buttons.items()}
    assert mouths["new"] == mouths["won"]
    assert mouths["new"] != mouths["lost"]


@pytest.mark.parametrize("status", ["new", "active", "won", "lost"])
def test_face_stays_within_centered_outer_diameter(status):
    size = 240
    baseline = skia.Surface(size, size)
    classic_bevel(baseline.getCanvas(), (0, 0, size, size), 3, "#C0C0C0", outline=.8)
    button = np.asarray(button_image(status, size))
    background = np.asarray(image_to_pillow(baseline.makeImageSnapshot()))
    changed = np.any(button != background, axis=2)
    ys, xs = np.nonzero(changed)
    assert xs.size > 0
    center = size / 2
    radius = size * .65 / 2
    # Pixel centers can touch an antialiased boundary by up to one pixel.
    assert xs.min() >= center - radius - 1 and xs.max() <= center + radius + 1
    assert ys.min() >= center - radius - 1 and ys.max() <= center + radius + 1
    assert (xs.min() + xs.max()) / 2 == pytest.approx(center - .5, abs=1)
    assert (ys.min() + ys.max()) / 2 == pytest.approx(center - .5, abs=1)


@pytest.mark.parametrize("zoom", [.5, .75, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("status", ["new", "active", "won", "lost"])
@pytest.mark.usefixtures("prepared_fonts")
def test_button_and_game_region_at_native_zoom(status, zoom):
    progress = 0.0 if status == "new" else .4
    game = generate_game(rows=4, columns=5, mine_count=3, status=status, progress=progress, seed=42)
    grid, grid_meta = render_board(game, style="classic", cell_size=24, zoom=zoom)
    panel, meta = render_game_region(game, style="classic", cell_size=24, zoom=zoom)
    effective_size = meta["style_parameters"]["cell_size"]
    layout = region_layout(grid.size, "classic", effective_size, zoom)
    assert panel.size == measure_game_region(4, 5, "classic", 24, zoom) == layout["size"]
    assert meta["boxes"]["reset_button"] == layout["reset_button"]
    x, y, right, bottom = layout["reset_button"]
    expected_size = max(1, round(26 * max(.25, zoom)))
    assert (right - x, bottom - y) == (expected_size, expected_size)
    integrated_button = panel.crop((x, y, right, bottom))
    standalone_button = button_image(status, expected_size, zoom)
    assert integrated_button.size == standalone_button.size == (expected_size, expected_size)
    integrated = np.asarray(integrated_button, dtype=np.int16)
    standalone = np.asarray(standalone_button, dtype=np.int16)
    differences = np.max(np.abs(integrated - standalone), axis=2)
    differing_pixels = np.count_nonzero(differences)
    max_channel_difference = int(differences.max())
    # Use the whole button area and enforce the 1% limit without rounding.
    if max_channel_difference > 8 or 100 * differing_pixels > differences.size:
        differing_fraction = differing_pixels / differences.size
        peak_position = np.unravel_index(differences.argmax(), differences.shape)
        sample_positions = [peak_position]
        sample_positions.extend(
            (row, col) for row, col in np.argwhere(differences)[:8]
            if (row, col) != peak_position
        )
        details = [
            (int(col), int(row), standalone[row, col].tolist(), integrated[row, col].tolist())
            for row, col in sample_positions
        ]
        pytest.fail(
            f"{differing_pixels}/{differences.size} button pixels differ "
            f"({differing_fraction:.2%}, limit 1%). "
            f"Maximum RGB channel difference is {max_channel_difference} (limit 8). "
            f"Sample pixels (x, y, expected RGB, actual RGB): {details}"
        )
    gx, gy = layout["grid_origin"]
    assert meta["boxes"]["grid"] == (gx, gy, gx + grid.width, gy + grid.height)
    assert panel.crop(meta["boxes"]["grid"]).tobytes() == grid.tobytes()
    assert meta["cell_boxes"][0][0] == tuple(
        value + (gx if index % 2 == 0 else gy)
        for index, value in enumerate(grid_meta["cell_boxes"][0][0])
    )


@pytest.mark.parametrize("style", [style for style in STYLES if style != "classic"])
@pytest.mark.usefixtures("prepared_fonts")
def test_other_styles_do_not_use_classic_smiley(style, monkeypatch):
    from synthetic_scenes.minesweeper.regions import classic

    game = generate_game(status="new", seed=42)
    before, metadata = render_game_region(game, style=style, cell_size=24)
    def unexpected_smiley(*args, **kwargs):
        raise AssertionError("Non-Classic styles must not draw the Classic button")
    monkeypatch.setattr(classic, "smiley", unexpected_smiley)
    after, after_metadata = render_game_region(game, style=style, cell_size=24)
    assert before.tobytes() == after.tobytes()
    assert metadata["boxes"] == after_metadata["boxes"]
