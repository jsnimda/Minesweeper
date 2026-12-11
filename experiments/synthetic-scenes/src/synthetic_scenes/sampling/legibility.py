"""Board-level activation and capture-scale assignment."""
import random


def legibility_enabled(policy, game_seed):
    """Sample a validated policy without consuming the scene RNG."""
    if policy.probability in (0, 1):
        return policy.probability == 1
    return random.Random(f"symbol_legibility:{game_seed}").random() < policy.probability


def apply_scene_legibility(scene, metadata, capture_scale):
    """Apply the already sampled decision using the fitted capture scale."""
    games = [w["content"] for w in scene["windows"] if w["type"] == "minesweeper"]
    for game, sampled in zip(games, metadata["games"], strict=True):
        if sampled["symbol_legibility_enabled"]:
            game["appearance"]["legibility_capture_scale"] = list(capture_scale)
