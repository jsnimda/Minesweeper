"""Board-level activation and capture-scale assignment."""
import random


def legibility_enabled(policy, game_seed):
    """Sample a validated policy without consuming the scene RNG."""
    if policy.probability in (0, 1):
        return policy.probability == 1
    return random.Random(f"symbol_legibility:{game_seed}").random() < policy.probability


def sample_legibility(policy, game_seed):
    enabled = legibility_enabled(policy, game_seed)
    return {"symbol_legibility_enabled": enabled,
            "min_flag_size": policy.min_flag_size, "min_mine_size": policy.min_mine_size,
            "minimum_glyph_height": policy.minimum_glyph_height(enabled)}


def apply_board_legibility(appearance, sampled):
    height = sampled.get("minimum_glyph_height")
    if height is not None:
        appearance["minimum_glyph_height"] = height
    if sampled["symbol_legibility_enabled"]:
        for key in ("min_flag_size", "min_mine_size"):
            if key in sampled:
                appearance[key] = sampled[key]


def apply_scene_legibility(scene, metadata, capture_scale):
    """Apply the already sampled decision using the fitted capture scale."""
    games = [w["content"] for w in scene["windows"] if w["type"] == "minesweeper"]
    for game, sampled in zip(games, metadata["games"], strict=True):
        apply_board_legibility(game["appearance"], sampled)
        if sampled["symbol_legibility_enabled"]:
            game["appearance"]["legibility_capture_scale"] = list(capture_scale)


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
