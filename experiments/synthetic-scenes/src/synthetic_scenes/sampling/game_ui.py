"""Sample game zoom independently of scene and board settings."""
from synthetic_scenes.sampling.policies.game_ui import GameUIPolicy
from synthetic_scenes.sampling.utils import choose


def sample_game_zoom(rng, *, policy: GameUIPolicy):
    return float(choose(rng, policy.game_zoom_weights))
