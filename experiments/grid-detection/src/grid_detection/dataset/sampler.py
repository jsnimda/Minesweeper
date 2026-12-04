
"""Sample logical synthetic desktop scenes without rendering."""

from collections.abc import Mapping
from copy import deepcopy
import math
import random

from synthetic_scenes.sampling.capture import resolve_capture_policy
from synthetic_scenes.sampling.minesweeper.appearance_sampling import prepare_fonts, resolve_appearance_policy, sample_appearance
from synthetic_scenes.render import fit_standalone, plan_game_windows
from synthetic_scenes.sampling import (
    choose, sample_board, sample_desktop as draw_desktop, sample_elapsed, sample_progress,
    sample_scale, typed_weights, scale_choices as _scale_choices, validate_desktop_appearance, validate_weights,
)

from .sampling_config import SAMPLING_CONFIG


def choose_group(rng: random.Random, groups: dict):
    """Choose a weighted group, then one option."""
    group = choose(
        rng,
        {name: data["weight"] for name, data in groups.items()},
    )
    return group, rng.choice(groups[group]["options"])


def _display_scale_policy(config) -> Mapping:
    """Validate a global scale mapping or a complete mapping by resolution group."""
    policy = config["display_scale"]
    if not isinstance(policy, Mapping) or not policy:
        raise ValueError("Display scale policy must be a nonempty mapping")
    if any(isinstance(value, Mapping) for value in policy.values()):
        if set(policy) != set(config["resolution"]):
            raise ValueError("Display scale groups must match resolution groups")
        for weights in policy.values():
            _scale_choices(weights)
    else:
        _scale_choices(policy)
    return policy


def _desktop_policy(config):
    return {key: config[key] for key in ("shell", "shell_styles", "color_scheme", "dock_height")} | {
        "visibility": config["component_visibility"]}


def sample_desktop(rng, config=SAMPLING_CONFIG):
    return draw_desktop(rng, _desktop_policy(config), accents=config)


def resolve_sampling(overrides=None):
    """Detach effective settings. Each task distribution replaces the named default."""
    options = {} if overrides is None else overrides
    if not isinstance(options, dict) or options.keys() - SAMPLING_CONFIG.keys():
        raise ValueError("Unknown detection sampling setting")
    config = deepcopy(SAMPLING_CONFIG | options)
    config["appearance"] = resolve_appearance_policy(config["appearance"])
    config["capture"] = resolve_capture_policy(SAMPLING_CONFIG["capture"], config["capture"])
    config["game_zoom"] = typed_weights(config["game_zoom"], float)
    display = config["display_scale"]
    if isinstance(display, Mapping) and any(isinstance(v, Mapping) for v in display.values()):
        config["display_scale"] = {group: typed_weights(weights, float) for group, weights in display.items()}
    else:
        config["display_scale"] = typed_weights(display, float)
    config["game_count"] = typed_weights(config["game_count"], int)
    config["extra_window_count"] = {group: typed_weights(weights, int)
                                    for group, weights in config["extra_window_count"].items()}
    config["custom_accent"] = {style: typed_weights(weights, bool)
                               for style, weights in config["custom_accent"].items()}
    _scale_choices(config["game_zoom"])
    _display_scale_policy(config)
    validate_desktop_appearance(_desktop_policy(config))
    for field, allowed in (("scene_mode", {"desktop", "game", "grid"}),
                           ("wallpaper_type", {"procedural", "artwork", "photographs"}),
                           ("wallpaper_placement", {"cover", "fit", "repeat"}),
                           ("finished_status", {"won", "lost"}),
                           ("game_progress", {"hidden", "early", "mid", "late", "finished"})):
        validate_weights(config[field], allowed, field)
    _validate_task_policy(config)
    return config


def _bounds(value, label, *, integer=False, minimum=0, maximum=math.inf):
    types = (int,) if integer else (int, float)
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(type(v) not in types or not math.isfinite(v) for v in value)
            or not minimum <= value[0] <= value[1] <= maximum):
        raise ValueError(f"Invalid {label} bounds")


def _validate_task_policy(config):
    for key in ("board_size", "cell_size", "resolution"):
        groups = config[key]
        if not isinstance(groups, dict) or any(not isinstance(g, dict) or "weight" not in g for g in groups.values()):
            raise ValueError(f"Invalid {key} groups")
        validate_weights({name: g["weight"] for name, g in groups.items()}, set(groups), key)
    for board in config["board_size"].values():
        if set(board) in ({"size", "weight"}, {"size", "mines", "weight"}):
            if (not isinstance(board["size"], (tuple, list)) or len(board["size"]) != 2
                    or any(type(v) is not int or v < 1 for v in board["size"]) or math.prod(board["size"]) < 2):
                raise ValueError("Invalid board size")
            if "mines" in board and (type(board["mines"]) is not int or not 0 < board["mines"] < math.prod(board["size"])):
                raise ValueError("Infeasible fixed mine count")
        elif set(board) == {"rows", "columns", "weight"}:
            for axis in ("rows", "columns"):
                _bounds(board[axis], axis, integer=True, minimum=1)
            if board["rows"][0] * board["columns"][0] < 2:
                raise ValueError("Board must allow a mine and a safe cell")
        else:
            raise ValueError("Invalid board_size group")
    for group in config["cell_size"].values():
        if set(group) != {"range", "weight"}:
            raise ValueError("Invalid cell_size group")
        _bounds(group["range"], "cell size", integer=True, minimum=8)
    for group in config["resolution"].values():
        if set(group) != {"options", "weight"} or not group["options"]:
            raise ValueError("Invalid screen resolution group")
        for size in group["options"]:
            if (not isinstance(size, (tuple, list)) or len(size) != 2 or any(type(v) is not int for v in size)
                    or size[0] < 320 or size[1] < 240):
                raise ValueError("Invalid screen resolution")
    budget = config["standalone_image_budget"]
    if set(budget) != {"max_dimension", "max_pixels"} or any(type(v) is not int or v < 1 for v in budget.values()):
        raise ValueError("Invalid standalone image budget")
    for key in ("custom_mine_density", "lost_progress_range"):
        _bounds(config[key], key, maximum=1)
    for key in ("accent_lightness", "accent_saturation"):
        _bounds(config[key], key, maximum=1)
    if not 0 < config["custom_mine_density"][0] <= config["custom_mine_density"][1] < 1:
        raise ValueError("Mine density must be inside (0, 1)")
    _bounds(config["elapsed_seconds"], "elapsed_seconds", integer=True)
    if set(config["progress_range"]) != {"early", "mid", "late"}:
        raise ValueError("Invalid active progress categories")
    for bounds in config["progress_range"].values():
        _bounds(bounds, "active progress", maximum=1)
        if not 0 < bounds[0] <= bounds[1] < 1:
            raise ValueError("Active progress must be inside (0, 1)")
    for weights in (config["game_count"], *config["extra_window_count"].values()):
        validate_weights(weights, {k for k in weights if k >= 0}, "window count")
    validate_weights(config["cleanliness"], set(config["extra_window_count"]), "cleanliness")
    validate_weights(config["application"], set(SAMPLING_CONFIG["application"]), "application")
    if set(config["custom_accent"]) != {"modern", "classic"}:
        raise ValueError("Invalid accent styles")
    for weights in config["custom_accent"].values():
        validate_weights(weights, {True, False}, "accent")


def sample_game(rng, *, config=SAMPLING_CONFIG, split="train", faces=None):
    """Sample one game using face availability prepared by the caller."""
    rows, columns, mine_count = sample_board(rng, config["board_size"], config["custom_mine_density"])
    _, status, progress = sample_progress(rng, config)
    groups = config["cell_size"]
    category = choose(rng, {name: group["weight"] for name, group in groups.items()})
    cell_size = rng.randint(*groups[category]["range"])
    zoom = sample_scale(rng, config["game_zoom"])
    appearance_seed = rng.getrandbits(64)
    appearance = sample_appearance(random.Random(appearance_seed), config["appearance"],
                                   split=split, cell_size=cell_size, zoom=zoom, faces=faces)
    return {"rows": rows, "columns": columns, "mine_count": mine_count,
            "status": status, "progress": progress, "seed": rng.getrandbits(64),
            "elapsed_seconds": sample_elapsed(rng, status, config["elapsed_seconds"]),
            "appearance": appearance}


def _fit_standalone_game(game, mode, config=SAMPLING_CONFIG):
    fit_standalone(game, mode, config["standalone_image_budget"], min(g["range"][0] for g in config["cell_size"].values()))


def sample_scene(seed: int | str = 42, *, sampling_metadata: dict | None = None,
                 config=SAMPLING_CONFIG, split="train", faces=None) -> dict:
    """Sample a scene, resolving cell sizes against its measured rendering area.

    Feasibility shrinks cells before retrying a scene; infeasible desktop layouts
    and standalone budgets bias the accepted distributions toward smaller boards.
    If supplied, sampling_metadata receives pre-fit cell sizes in game order.
    Batch callers should prepare and pass font face availability before sampling.
    """
    rng = random.Random(seed)
    # Validate both distributions even when a scene does not use one of them.
    _scale_choices(config["game_zoom"])
    display_policy = _display_scale_policy(config)
    validate_desktop_appearance(_desktop_policy(config))
    mode = choose(rng, config["scene_mode"])
    if sampling_metadata is not None:
        sampling_metadata['attempt'] = {'scene_mode': mode}
    if mode == "desktop":
        resolution_group, (width, height) = choose_group(rng, config["resolution"])
        if sampling_metadata is not None:
            sampling_metadata["resolution_group"] = resolution_group
        scale_weights = (display_policy[resolution_group]
                         if resolution_group in display_policy else display_policy)
        display_scale = sample_scale(rng, scale_weights)
        desktop = sample_desktop(rng, config)
        game_count = choose(rng, config["game_count"])
        if sampling_metadata is not None:
            sampling_metadata['attempt'].update(resolution_group=resolution_group, screen_width=width,
                screen_height=height, display_scale=display_scale, shell=desktop['shell'],
                desktop_style=desktop['style'], color_scheme=desktop['color_scheme'])
    else:
        game_count = 1

    if sampling_metadata is not None:
        sampling_metadata['attempt']['game_count'] = game_count
    windows = [{"type": "minesweeper", "content": sample_game(rng, config=config, split=split, faces=faces)}
               for _ in range(game_count)]
    if sampling_metadata is not None:
        sampling_metadata['attempt']['boards'] = [
            {'rows': w['content']['rows'], 'columns': w['content']['columns'],
             'appearance': deepcopy(w['content']['appearance'])}
            for w in windows]
        sampling_metadata["sampled_cell_sizes"] = [
            window["content"]["appearance"]["cell_size"] for window in windows
        ]
    layout_seed = rng.getrandbits(64)
    result = {"mode": mode, "seed": seed, "layout_seed": layout_seed, "windows": windows}
    if mode == "desktop":
        games = [(index, window["content"]) for index, window in enumerate(windows)]
        # Check feasibility here while leaving the requested cell sizes intact.
        # The renderer repeats this deterministic plan and reports its resolution.
        plan_game_windows(games, (width, height), desktop, layout_seed, display_scale)

        cleanliness = choose(rng, config["cleanliness"])
        extra_count = choose(rng, config["extra_window_count"][cleanliness])
        windows.extend({"type": choose(rng, config["application"]), "seed": rng.getrandbits(64)}
                       for _ in range(extra_count))
        if sampling_metadata is not None:
            sampling_metadata['attempt'].update(cleanliness=cleanliness, application_count=extra_count)
        category = choose(rng, config["wallpaper_type"])
        wallpaper = {"category": category, "seed": rng.getrandbits(64)}
        if category != "procedural":
            wallpaper["placement"] = choose(rng, config["wallpaper_placement"])
        result.update(screen={"width": width, "height": height, "scale": display_scale}, desktop=desktop,
                      wallpaper=wallpaper, cleanliness=cleanliness)
    else:
        _fit_standalone_game(windows[0]["content"], mode, config)
    return result


def sample_scenes(
    count: int,
    seed: int = 42,
) -> list[dict]:
    """Prepare fonts once and sample a batch of scenes."""
    if count < 0:
        raise ValueError("count must be nonnegative")

    if not count:
        return []
    config = resolve_sampling()
    standalone = any(config['scene_mode'].get(mode, 0) for mode in ('game', 'grid'))
    desktop_boards = config['scene_mode'].get('desktop', 0) and any(
        number and weight for number, weight in config['game_count'].items()
    )
    splits = ['train'] if standalone or desktop_boards else []
    fonts = prepare_fonts(config['appearance'], splits)
    return [
        sample_scene(seed + index, config=config, faces=fonts['supported_bold'])
        for index in range(count)
    ]
