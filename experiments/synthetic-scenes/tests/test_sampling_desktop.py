"""Desktop and game UI sampling contracts."""
import json
from random import Random

import pytest

from synthetic_scenes.sampling.constants.desktop import (
    DISPLAY_SCALE_WEIGHTS_BY_CATEGORY,
    RESOLUTION_CATEGORY_WEIGHTS,
    RESOLUTION_OPTIONS,
)
from synthetic_scenes.sampling.desktop import sample_applications, sample_desktop, sample_resolution, sample_shell, sample_visibility, sample_wallpaper
from synthetic_scenes.sampling.game_ui import sample_game_zoom
from synthetic_scenes.sampling.policies.desktop import DesktopPolicy
from synthetic_scenes.sampling.policies.game_ui import GameUIPolicy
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


def test_resolution_inventory_and_scale_distributions():
    assert RESOLUTION_CATEGORY_WEIGHTS == {
        "retro": 10,
        "low_res": 25,
        "full_hd": 25,
        "qhd": 20,
        "high_dpi": 5,
        "uhd": 5,
        "ultrawide": 5,
        "portrait": 5,
    }
    assert RESOLUTION_OPTIONS == {
        "retro": ((800, 600), (1024, 768), (1280, 960)),
        "low_res": ((1280, 720), (1280, 800), (1366, 768), (1440, 900), (1600, 900)),
        "full_hd": ((1920, 1080), (1920, 1200)),
        "qhd": ((2560, 1440), (2560, 1600)),
        "high_dpi": ((2880, 1800),),
        "uhd": ((3840, 2160),),
        "ultrawide": ((2560, 1080), (3440, 1440)),
        "portrait": ((1080, 1920),),
    }
    expected = {
        "retro": (5, 90, 5, 0, 0, 0),
        "low_res": (5, 80, 12, 3, 0, 0),
        "full_hd": (2, 60, 25, 10, 3, 0),
        "qhd": (2, 40, 30, 20, 5, 3),
        "high_dpi": (0, 5, 10, 20, 20, 45),
        "uhd": (0, 5, 15, 30, 20, 30),
        "ultrawide": (2, 60, 25, 10, 2, 1),
        "portrait": (2, 65, 23, 10, 0, 0),
    }
    scales = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
    assert DISPLAY_SCALE_WEIGHTS_BY_CATEGORY == {
        category: dict(zip(scales, weights)) for category, weights in expected.items()
    }
    assert sum(map(len, RESOLUTION_OPTIONS.values())) == 17


def test_category_choice_custom_options_and_roundtrip():
    options = {
        "custom": ((1700, 1000), (1800, 1000)),
        "other": ((1200, 800),),
    }
    scales = {
        "custom": {
            1.25: 1,
        },
        "other": {
            2.0: 1,
        },
    }
    policy = DesktopPolicy(
        resolution_category_weights={"custom": 1},
        resolution_options=options,
        display_scale_weights_by_category=scales,
    )
    other = DesktopPolicy(
        resolution_category_weights={"other": 1},
        resolution_options=options,
        display_scale_weights_by_category=scales,
    )
    assert sample_resolution(Random(3), policy=other) == {
        "screen": {"width": 1200, "height": 800, "scale": 2.0},
        "resolution_category": "other",
    }
    scales["custom"][1.25] = 0
    options["custom"] = ((900, 700),)
    rng = Random(22)
    samples = [sample_resolution(rng, policy=policy) for _ in range(50)]
    assert {sample["screen"]["width"] for sample in samples} == {1700, 1800}
    assert all(sample["screen"]["scale"] == 1.25 for sample in samples)
    assert all(sample["resolution_category"] == "custom" for sample in samples)
    restored = DesktopPolicy.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert restored == policy
    assert sample_resolution(Random(5), policy=restored) == sample_resolution(Random(5), policy=policy)


def test_scale_policy_rejects_incomplete_or_invalid_categories():
    for replacement in (None, {}, {0: 1}, {1.0: 0}, {1.0: -1}, {True: 1}):
        weights = {key: dict(value) for key, value in DISPLAY_SCALE_WEIGHTS_BY_CATEGORY.items()}
        weights["retro"] = replacement
        with pytest.raises(ValueError):
            DesktopPolicy(display_scale_weights_by_category=weights)
    missing = dict(DISPLAY_SCALE_WEIGHTS_BY_CATEGORY)
    missing.pop("retro")
    with pytest.raises(ValueError):
        DesktopPolicy(display_scale_weights_by_category=missing)
    with pytest.raises(ValueError):
        DesktopPolicy(resolution_category_weights={"unknown": 1})
    with pytest.raises(ValueError):
        DesktopPolicy(resolution_options={"custom": ()}, display_scale_weights_by_category={"custom": {1.0: 1}},
                      resolution_category_weights={"custom": 1})


@pytest.mark.parametrize("shell", ["dock", "top_panel"])
def test_non_taskbar_shells_always_sample_modern(shell):
    policy = DesktopPolicy(shell_weights={shell: 1}, taskbar_style_weights={"classic": 1})
    assert all(sample_shell(Random(seed), policy=policy)["style"] == "modern" for seed in range(50))


def test_taskbar_style_weights_and_roundtrip():
    policy = DesktopPolicy(shell_weights={"taskbar": 1})
    other = DesktopPolicy()
    assert policy.taskbar_style_weights is not other.taskbar_style_weights
    rng = Random(17)
    assert {sample_shell(rng, policy=policy)["style"] for _ in range(100)} == {"modern", "classic"}
    weights = {"classic": 1}
    custom = DesktopPolicy(shell_weights={"taskbar": 1}, taskbar_style_weights=weights)
    weights["classic"] = 0
    assert sample_shell(Random(1), policy=custom)["style"] == "classic"
    assert DesktopPolicy.from_dict(json.loads(json.dumps(custom.to_dict()))) == custom
    assert "shell_style_weights_by_shell" not in custom.to_dict()
    with pytest.raises(ValueError):
        DesktopPolicy(taskbar_style_weights={"other": 1})


@pytest.mark.parametrize("shell", ["dock", "top_panel"])
def test_non_taskbar_sampling_skips_style_draw(monkeypatch, shell):
    from synthetic_scenes.sampling import desktop as sampler

    policy = DesktopPolicy(shell_weights={shell: 1})
    calls = []
    original = sampler.choose

    def record(rng, weights):
        calls.append(weights)
        return original(rng, weights)

    monkeypatch.setattr(sampler, "choose", record)
    sampler.sample_shell(Random(1), policy=policy)
    assert len(calls) == 2
    assert calls[0] is policy.shell_weights
    assert calls[1] is policy.color_scheme_weights_by_style["modern"]
