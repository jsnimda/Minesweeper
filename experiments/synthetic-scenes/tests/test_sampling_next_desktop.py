"""Desktop and game UI sampling contracts."""
import json
from random import Random

import pytest

from synthetic_scenes.sampling_next.desktop import sample_applications, sample_desktop, sample_resolution, sample_visibility, sample_wallpaper
from synthetic_scenes.sampling_next.game_ui import sample_game_zoom
from synthetic_scenes.sampling_next.policies.desktop import DesktopPolicy
from synthetic_scenes.sampling_next.policies.game_ui import GameUIPolicy
from synthetic_scenes.schema import ApplicationWindow, DesktopSpec, ScreenSpec, WallpaperSpec


def test_json_roundtrip_and_reproducibility():
    policy = DesktopPolicy()
    restored = DesktopPolicy.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert restored == policy
    assert sample_desktop(Random(42), policy=policy) == sample_desktop(Random(42), policy=restored)
    result = sample_desktop(Random(42), policy=policy)
    ScreenSpec.model_validate(result["screen"])
    DesktopSpec.model_validate(result["desktop"])
    WallpaperSpec.model_validate(result["wallpaper"])
    for window in result["windows"]:
        ApplicationWindow.model_validate(window)
    json.dumps(result)


def test_zoom_policy():
    policy = GameUIPolicy(game_zoom_weights={1.25: 1})
    assert sample_game_zoom(Random(1), policy=policy) == 1.25
    assert GameUIPolicy.from_dict(json.loads(json.dumps(policy.to_dict()))) == policy
    with pytest.raises(ValueError):
        GameUIPolicy(game_zoom_weights={0: 1})


def test_conditionals_and_overrides():
    policy = DesktopPolicy(resolution_category_weights={"portrait": 1}, shell_weights={"dock": 1},
                           component_visibility_probabilities={"show_taskbar": 0, "show_dock": 1, "show_status_bar": 0, "show_top_panel": 0},
                           dock_height_weights={"small": 1}, cleanliness_weights={"minimal": 1},
                           wallpaper_type_weights={"procedural": 1})
    resolution = sample_resolution(Random(2), policy=policy)
    assert (resolution["screen"]["width"], resolution["screen"]["height"]) == (1080, 1920)
    visible = sample_visibility(Random(2), shell="dock", policy=policy)
    assert visible["desktop"]["show_dock"] and not visible["desktop"]["show_status_bar"]
    assert 32 <= visible["desktop"]["dock_height"] <= 47
    assert sample_applications(Random(2), policy=policy)["windows"] == []
    assert "placement" not in sample_wallpaper(Random(2), policy=policy)
    result = sample_desktop(Random(2), policy=policy)
    assert result["desktop"]["shell"] == "dock"


def test_invalid_settings_and_copy():
    probabilities = {"show_taskbar": 1, "show_dock": 1, "show_status_bar": 1, "show_top_panel": 1}
    policy = DesktopPolicy(component_visibility_probabilities=probabilities)
    probabilities["show_dock"] = 0
    assert policy.component_visibility_probabilities["show_dock"] == 1
    with pytest.raises(ValueError):
        DesktopPolicy(component_visibility_probabilities={"show_dock": 2})
