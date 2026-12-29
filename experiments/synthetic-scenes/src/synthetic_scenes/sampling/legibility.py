"""Native board requirements and capture diagnostics."""


def sample_legibility(policy):
    return {"min_flag_size": policy.min_flag_size, "min_mine_size": policy.min_mine_size,
            "minimum_glyph_height": policy.min_glyph_height}


def apply_board_legibility(appearance, sampled, capture_scale, *, pitch_scale=None):
    """Generic capture only affects final dimensions. Pass pitch_scale for lattice resizing."""
    keys = ("minimum_glyph_height", "min_flag_size", "min_mine_size")
    for key in keys:
        if sampled.get(key) is not None:
            appearance[key] = sampled[key]
        elif key in sampled:
            appearance.pop(key, None)
    appearance.pop("legibility_pitch_scale", None)
    if any(appearance.get(key) is not None for key in keys):
        appearance["legibility_capture_scale"] = list(capture_scale)
        if pitch_scale is not None:
            appearance["legibility_pitch_scale"] = list(pitch_scale)
    else:
        appearance.pop("legibility_capture_scale", None)


def apply_scene_legibility(scene, metadata, capture_scale, *, pitch_scale=None):
    games = [w["content"] for w in scene["windows"] if w["type"] == "minesweeper"]
    for game, sampled in zip(games, metadata["games"], strict=True):
        apply_board_legibility(game["appearance"], sampled, capture_scale, pitch_scale=pitch_scale)


def ensure_native_cell_size(game, sampled, *, rng, board_policy=None, display_scale=1.):
    """Keep the sampled appearance and try larger logical sizes within the native cap."""
    from synthetic_scenes.minesweeper.geometry import drawing_scale, effective_cell_size
    from synthetic_scenes.minesweeper.renderer import glyph_diagnostics
    from synthetic_scenes.source_rejection import SourceRejected
    from .board import resolution_cap, sample_native_cell_size
    from .policies.board import BoardPolicy

    if board_policy is None:
        board_policy = BoardPolicy()

    appearance = game["appearance"]
    zoom = drawing_scale(appearance["zoom"], display_scale)
    cap = resolution_cap(game["rows"], game["columns"], policy=board_policy)
    minimum = sampled["minimum_glyph_height"]
    initial = appearance["cell_size"]
    attempts = 0
    # Apply zoom and display scaling before checking the native body.
    candidates = [n for n in range(board_policy.min_native_cell_size, cap + 1)
                  if board_policy.min_native_cell_size <= effective_cell_size(n, zoom) <= cap]
    start = initial
    if candidates and initial not in candidates:
        start = sample_native_cell_size(rng, cap, policy=board_policy, lower=candidates[0], upper=candidates[-1])
    for logical in candidates:
        if logical < start:
            continue
        native_cell_size = effective_cell_size(logical, zoom)
        if minimum is not None:
            attempts += 1
            try:
                diagnostic = glyph_diagnostics(appearance, native_cell_size, minimum)
            except ValueError as exc:
                if not str(exc).startswith(("No outline for required glyph", "Invalid outline bounds")):
                    raise
                error = SourceRejected(str(exc), reason="native_legibility")
                error.glyph_checks = attempts
                raise error from exc
            if not diagnostic["minimum_met"]:
                continue
        appearance["cell_size"] = logical
        sampled["native_cell_size_adjustment"] = {"initial": initial, "glyph_checks": attempts}
        if start != initial:
            sampled["native_cell_size_adjustment"]["zoom_adjusted"] = start
        return
    error = SourceRejected(f"No feasible native cell size from {initial} to {cap} for glyph height {minimum}",
                           reason="native_legibility")
    error.glyph_checks = attempts
    raise error


def validate_fitted_size(appearance, logical, minimum, *, cap, board_policy=None, display_scale=1.):
    from synthetic_scenes.minesweeper.geometry import drawing_scale, effective_cell_size
    from synthetic_scenes.minesweeper.renderer import glyph_diagnostics
    from synthetic_scenes.source_rejection import SourceRejected
    from .policies.board import BoardPolicy

    if board_policy is None:
        board_policy = BoardPolicy()

    native_cell_size = effective_cell_size(logical, drawing_scale(appearance.get("zoom", 1.), display_scale))
    if not board_policy.min_native_cell_size <= native_cell_size <= cap:
        raise SourceRejected(f"Fitted native body {native_cell_size}px outside {board_policy.min_native_cell_size}–{cap}px",
                             reason="native_legibility")
    if minimum is not None and not glyph_diagnostics(appearance, native_cell_size, minimum)["minimum_met"]:
        raise SourceRejected("Fitted native glyph height below minimum", reason="native_legibility")
