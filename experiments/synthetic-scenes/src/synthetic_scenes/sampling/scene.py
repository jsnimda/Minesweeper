"""Compose requested scenes without rendering or placement."""
from synthetic_scenes.sampling.appearance.appearance import sample_appearance
from synthetic_scenes.sampling.appearance.numeric import sample_numeric_appearance
from synthetic_scenes.sampling.board import sample_board, sample_board_count
from synthetic_scenes.sampling.capture import sample_capture
from synthetic_scenes.sampling.desktop import sample_desktop
from synthetic_scenes.sampling.game_ui import sample_game_zoom
from synthetic_scenes.sampling.gameplay import sample_gameplay
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.legibility import sample_legibility, ensure_native_cell_size


def sample_game_content(rng, *, policy: SamplingPolicy, board_count, split, faces=None,
                        min_dimension=None, max_dimension=None, numeric_controls=True, display_scale=1.):
    """Return renderer content and separate sampling provenance."""
    board = sample_board(rng, board_count=board_count, policy=policy.board,
                         min_dimension=min_dimension, max_dimension=max_dimension)
    gameplay = sample_gameplay(rng, policy=policy.gameplay)
    appearance = sample_appearance(rng, split=split, faces=faces, policy=policy.appearance)
    fields = dict(appearance["appearance"])
    fields.update(cell_size=board["cell_size"], zoom=sample_game_zoom(rng, policy=policy.game_ui))
    content = {
        "rows": board["rows"],
        "columns": board["columns"],
        "mine_count": board["mine_count"],
        "status": gameplay["status"],
        "progress": gameplay["progress"],
        "elapsed_seconds": gameplay["elapsed_seconds"],
        "generation_mode": gameplay["generation_mode"],
        "seed": rng.getrandbits(64),
        "appearance": fields,
    }
    numeric_metadata = {}
    if numeric_controls and policy.game_ui.numeric_mixed_probability > 0:
        numeric = sample_numeric_appearance(
            game_seed=content["seed"], style=fields["style"], split=split, faces=faces, policy=policy,
        )
        if numeric is not None:
            fields["numeric_appearance"] = numeric
        numeric_metadata["numeric_appearance_mode"] = "mixed" if numeric is not None else "default"
    if "question_mark_limit" in gameplay:
        content["question_mark_limit"] = gameplay["question_mark_limit"]
    result = {
        "content": content,
        "metadata": {
            **numeric_metadata,
            "board": board,
            "gameplay_category": gameplay["category"],
            "generation_mode": gameplay["generation_mode"],
            "appearance": appearance["metadata"],
            **sample_legibility(policy.legibility, content["seed"]),
        },
    }

    ensure_native_cell_size(content, result["metadata"], rng=rng, board_policy=policy.board, display_scale=display_scale)
    return result


def sample_scene(rng, *, mode, policy: SamplingPolicy, split, faces=None, min_dimension=None,
                 max_dimension=None, extent=False):
    """Sample a scene request, capture parameters, and their provenance."""
    if mode not in ("desktop", "game", "grid"):
        raise ValueError("Unknown scene mode")
    if split not in ("train", "val", "test"):
        raise ValueError("Unknown split")
    if type(extent) is not bool:
        raise ValueError("extent must be a boolean")
    if policy.board.target_pitch and (mode != "grid" or extent):
        raise ValueError("Target pitch requires a standalone grid")
    if extent:
        policy.capture.validate_extent()
    scene = {
        "mode": mode,
        "seed": rng.getrandbits(64),
        "layout_seed": rng.getrandbits(64),
        "windows": [],
    }
    metadata = {"games": []}
    if mode == "desktop":
        desktop = sample_desktop(rng, policy=policy.desktop)
        for key in ("screen", "desktop", "wallpaper", "cleanliness"):
            scene[key] = desktop[key]
        count = sample_board_count(rng, policy=policy.board)
        metadata.update(board_count=count, desktop=desktop["metadata"])
    else:
        count = 1
    for _ in range(count):
        game = sample_game_content(rng, policy=policy, board_count=count, split=split, faces=faces,
                                   min_dimension=min_dimension, max_dimension=max_dimension, numeric_controls=mode != "grid",
                                   display_scale=scene.get("screen", {}).get("scale", 1.))
        scene["windows"].append({"type": "minesweeper", "content": game["content"]})
        metadata["games"].append(game["metadata"])
    if mode == "desktop":
        scene["windows"].extend(desktop["windows"])
    capture = sample_capture(rng, policy=policy.capture, extent=extent)
    metadata["capture"] = capture["metadata"]
    return {"scene": scene, "capture": capture["parameters"], "metadata": metadata}
