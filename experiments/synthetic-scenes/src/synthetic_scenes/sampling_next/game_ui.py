"""Sample game zoom independently of scene and board settings."""
from synthetic_scenes.sampling_next.policies.game_ui import GameUIPolicy
from synthetic_scenes.sampling_next.utils import choose


def sample_game_zoom(rng, *, policy: GameUIPolicy):
    return float(choose(rng, policy.game_zoom_weights))
